//! Unified pure-Rust Simulation-Based Inference (`numenomics sbi`) subcommands backed by
//! [`numenomics_sbi::prism`] and canonical `.numsbi/v1` artifacts.
//!
//! Subcommands:
//! - `fit`: fit a CPU `f64` Prism portfolio on dense or structured ragged `(theta, y)` datasets
//!   and write a contract-verified `.numsbi/v1` JSON artifact atomically.
//! - `verify`: verify any `.numsbi/v1` (`Prism` or `GraphIr`, CPU- or GPU-trained) artifact
//!   offline against [`NumsbiArtifactV1::verify_contract`], emitting structured receipts symmetric
//!   with `plan_validator check-sbi`.
//! - `sample`: draw amortized posterior samples (or HZ-PSIS prior-shift resampled draws) from a
//!   verified `.numsbi/v1` artifact.
//! - `log-prob`: evaluate normalized `log q(theta | y)` and split-conformal HPD membership,
//!   failing closed on `PosteriorSampler` artifacts and support-boundary saturation.
//! - `compare`: fit and evaluate calibrated multi-model [`PrismModelComparison`] with conformal
//!   all-OOD abstention (`bf_suppressed: true` when `OodAbstain`).
//! - `diagnose`: inspect portfolio calibration, stacking weights, and optional observation OOD
//!   diagnostics on a verified `.numsbi/v1` artifact.
//! - `verify-policy`: verify any `sbi-policy/v1` (`non_fm` or `escalation`) descriptor offline
//!   against the Wave 4 Lean/Rust contract verifiers (`verify_non_fm_policy` /
//!   `verify_escalation_policy`), symmetric with `plan_validator check-sbi-policy`.
//! - `escalate`: run the deterministic 3-tier `Prism -> Cascade` / defensive `TSNPE` escalation
//!   router (`decide_escalation_route`) and emit a contract-verified `sbi-policy/v1` descriptor.

#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::stats::quantile_sorted;
use numenomics_sbi::SbiError;
use numenomics_sbi::prism::{
    ArtifactCapability, ArtifactPayloadV1, EscalationInputs, ExportedDensePosterior,
    ExportedStructuredPosterior, GpuArchTier, GradParityReceipt, ModelComparisonConfig,
    ModelComparisonVerdict, NUMSBI_SCHEMA_V1, NumsbiArtifactV1, NumsbiProvenanceV1,
    ObservationSchema, ParamSupport, ParityEvidence, Prism, PrismArtifact, PrismConfig,
    PrismModelComparison, SbiEscalationPolicyV1, SbiNonFmPolicyV1, TrainBackendKind,
    TrainPrecisionMode, TypedGraphIrArtifact, decide_escalation_route,
    prior_shift_resample_from_log_ratios, support_forward_vec, verify_escalation_policy,
    verify_non_fm_policy,
};
use serde_json::{Value, json};

use crate::atomic_write::write_atomic;

/// Parsed `numenomics sbi <action>` command.
#[derive(Debug, Clone, PartialEq)]
pub struct SbiArgs {
    /// Action to execute.
    pub action: SbiAction,
}

/// Supported `numenomics sbi` actions.
#[derive(Debug, Clone, PartialEq)]
pub enum SbiAction {
    /// Fit a CPU `f64` Prism artifact and write a verified `.numsbi/v1` JSON file.
    Fit(SbiFitArgs),
    /// Verify a `.numsbi/v1` artifact offline against the contract verifier.
    Verify(SbiVerifyArgs),
    /// Sample amortized posterior draws (or prior-shift weighted draws) from an artifact.
    Sample(SbiSampleArgs),
    /// Evaluate normalized posterior `log q(theta | y)` (fails closed on `PosteriorSampler`).
    LogProb(SbiLogProbArgs),
    /// Calibrated multi-model comparison with conformal all-OOD abstention.
    Compare(SbiCompareArgs),
    /// Report held-out calibration, stacking weights, and optional observation OOD score.
    Diagnose(SbiDiagnoseArgs),
    /// Verify an `sbi-policy/v1` (`non_fm` or `escalation`) JSON descriptor offline.
    VerifyPolicy(SbiVerifyPolicyArgs),
    /// Compute and emit a contract-verified 3-tier `sbi-policy/v1` escalation descriptor.
    Escalate(SbiEscalateArgs),
}

/// Schema override for `sbi fit` / `sbi compare`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SbiSchemaFlag {
    /// Fixed-length dense observation vector `[d_y]`.
    Dense,
    /// Exchangeable variable-`N` set of `[item_dim]` items.
    ExchangeableSet,
    /// Nested multilevel set of `[item_dim]` items (column 0 = group ID).
    NestedSet,
    /// Variable-length 1D sequence of `[channels]` timesteps.
    Sequence1D,
}

/// Arguments for `numenomics sbi fit`.
#[derive(Debug, Clone, PartialEq)]
pub struct SbiFitArgs {
    /// Path to JSON training dataset `{theta, y, [supports], [schema]}`.
    pub data: PathBuf,
    /// Output path for the verified `.numsbi/v1` JSON artifact.
    pub out: PathBuf,
    /// Optional schema override (`dense|set|nested-set|sequence`).
    pub schema: Option<SbiSchemaFlag>,
    /// Optional `model_id` recorded in `.numsbi/v1` provenance.
    pub model_id: Option<String>,
    /// Optional `artifact_id` recorded in `.numsbi/v1` provenance.
    pub artifact_id: Option<String>,
    /// Optional `simulator_version` recorded in `.numsbi/v1` provenance.
    pub simulator_version: Option<String>,
    /// Deterministic Philox root seed.
    pub seed: u64,
    /// Optional max neural training epochs override.
    pub epochs: Option<usize>,
    /// Optional hidden layer width override.
    pub hidden: Option<usize>,
    /// Mini-batch size override.
    pub batch_size: Option<usize>,
    /// Print machine-readable JSON output.
    pub json: bool,
}

/// Arguments for `numenomics sbi verify`.
#[derive(Debug, Clone, PartialEq)]
pub struct SbiVerifyArgs {
    /// Path to `.numsbi/v1` artifact JSON file.
    pub artifact: PathBuf,
    /// Print structured JSON receipt symmetric with `plan_validator check-sbi`.
    pub json: bool,
}

/// Arguments for `numenomics sbi sample`.
#[derive(Debug, Clone, PartialEq)]
pub struct SbiSampleArgs {
    /// Path to `.numsbi/v1` artifact JSON file.
    pub artifact: PathBuf,
    /// Path to observed `y` JSON file (`{"y": ...}` or bare array).
    pub obs: PathBuf,
    /// Number of posterior draws to emit (`default: 1000`).
    pub draws: usize,
    /// Deterministic Philox sampling seed.
    pub seed: u64,
    /// Optional JSON file containing `{candidates, log_ratios}` for HZ-PSIS prior-shift resampling.
    pub prior_shift: Option<PathBuf>,
    /// Optional output path (`.csv` or `.json`) written atomically.
    pub out: Option<PathBuf>,
    /// Print machine-readable JSON output.
    pub json: bool,
}

/// Arguments for `numenomics sbi log-prob`.
#[derive(Debug, Clone, PartialEq)]
pub struct SbiLogProbArgs {
    /// Path to `.numsbi/v1` artifact JSON file.
    pub artifact: PathBuf,
    /// Path to observed `y` JSON file.
    pub obs: PathBuf,
    /// Path to query `theta` JSON file (`[d]` or `[[d], ...]` or `{"theta": ...}`).
    pub theta: PathBuf,
    /// Print machine-readable JSON output.
    pub json: bool,
}

/// Arguments for `numenomics sbi compare`.
#[derive(Debug, Clone, PartialEq)]
pub struct SbiCompareArgs {
    /// Path to candidate-models JSON dataset `{models: [{name, y}, ...], [schema]}`.
    pub data: PathBuf,
    /// Path to observed `y` JSON file.
    pub obs: PathBuf,
    /// Optional schema override (`dense|set|nested-set|sequence`).
    pub schema: Option<SbiSchemaFlag>,
    /// Conformal all-OOD significance level `alpha_ood in [0, 1)`.
    pub alpha_ood: f64,
    /// Deterministic Philox seed.
    pub seed: u64,
    /// Optional max training epochs override.
    pub epochs: Option<usize>,
    /// Optional hidden layer width override.
    pub hidden: Option<usize>,
    /// Print machine-readable JSON output.
    pub json: bool,
}

/// Arguments for `numenomics sbi diagnose`.
#[derive(Debug, Clone, PartialEq)]
pub struct SbiDiagnoseArgs {
    /// Path to `.numsbi/v1` artifact JSON file.
    pub artifact: PathBuf,
    /// Optional observed `y` JSON file to also score OOD distance/flag.
    pub obs: Option<PathBuf>,
    /// Print machine-readable JSON output.
    pub json: bool,
}

/// Arguments for `numenomics sbi verify-policy`.
#[derive(Debug, Clone, PartialEq)]
pub struct SbiVerifyPolicyArgs {
    /// Path to an `sbi-policy/v1` JSON file (`kind: "non_fm" | "escalation"`).
    pub policy: PathBuf,
    /// Print structured JSON receipt symmetric with `plan_validator check-sbi-policy`.
    pub json: bool,
}

/// Arguments for `numenomics sbi escalate`.
#[derive(Debug, Clone, PartialEq)]
pub struct SbiEscalateArgs {
    /// Path to JSON escalation inputs (`ood_rejected`, `psis_k_hat`, `has_explicit_likelihood`, ...).
    pub input: PathBuf,
    /// Optional output path to write the verified `sbi-policy/v1` JSON descriptor atomically.
    pub out: Option<PathBuf>,
    /// Print machine-readable `sbi-policy/v1` JSON descriptor.
    pub json: bool,
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for `{flag}`"))
}

fn parse_schema_str(raw: &str) -> Result<SbiSchemaFlag, String> {
    match raw.to_ascii_lowercase().as_str() {
        "dense" => Ok(SbiSchemaFlag::Dense),
        "set" | "exchangeable_set" | "exchangeable-set" => Ok(SbiSchemaFlag::ExchangeableSet),
        "nested_set" | "nested-set" | "nested" => Ok(SbiSchemaFlag::NestedSet),
        "sequence" | "sequence_1d" | "sequence-1d" | "seq" => Ok(SbiSchemaFlag::Sequence1D),
        other => Err(format!(
            "invalid schema `{other}` (expected dense, set, nested-set, or sequence)"
        )),
    }
}

fn parse_usize_pos(raw: &str, flag: &str) -> Result<usize, String> {
    let val: usize = raw
        .parse()
        .map_err(|_| format!("invalid integer `{raw}` for `{flag}`"))?;
    if val == 0 {
        return Err(format!("`{flag}` must be >= 1"));
    }
    Ok(val)
}

/// Parse `numenomics sbi <subcommand> [options]`.
///
/// # Errors
/// Returns a diagnostic message on unknown action, missing required options, or invalid flag values.
pub(crate) fn parse_sbi(args: &[String]) -> Result<SbiArgs, String> {
    let Some((sub, rest)) = args.split_first() else {
        return Err(
            "missing `sbi` subcommand (expected fit, verify, sample, log-prob, compare, diagnose, verify-policy, or escalate)"
                .to_owned(),
        );
    };
    let action = match sub.as_str() {
        "fit" => SbiAction::Fit(parse_fit(rest)?),
        "verify" => SbiAction::Verify(parse_verify(rest)?),
        "sample" => SbiAction::Sample(parse_sample(rest)?),
        "log-prob" | "log_prob" => SbiAction::LogProb(parse_log_prob(rest)?),
        "compare" => SbiAction::Compare(parse_compare(rest)?),
        "diagnose" => SbiAction::Diagnose(parse_diagnose(rest)?),
        "verify-policy" | "verify_policy" => SbiAction::VerifyPolicy(parse_verify_policy(rest)?),
        "escalate" => SbiAction::Escalate(parse_escalate(rest)?),
        other => {
            return Err(format!(
                "unknown `sbi` subcommand `{other}` (expected fit, verify, sample, log-prob, compare, diagnose, verify-policy, or escalate)"
            ));
        }
    };
    Ok(SbiArgs { action })
}

fn parse_fit(args: &[String]) -> Result<SbiFitArgs, String> {
    let mut data: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut schema: Option<SbiSchemaFlag> = None;
    let mut model_id: Option<String> = None;
    let mut artifact_id: Option<String> = None;
    let mut simulator_version: Option<String> = None;
    let mut seed: u64 = 42;
    let mut epochs: Option<usize> = None;
    let mut hidden: Option<usize> = None;
    let mut batch_size: Option<usize> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data = Some(PathBuf::from(next_val(args, &mut i, "--data")?)),
            "--out" | "-o" => out = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--schema" => schema = Some(parse_schema_str(next_val(args, &mut i, "--schema")?)?),
            "--model-id" => model_id = Some(next_val(args, &mut i, "--model-id")?.to_owned()),
            "--artifact-id" => {
                artifact_id = Some(next_val(args, &mut i, "--artifact-id")?.to_owned());
            }
            "--simulator-version" => {
                simulator_version = Some(next_val(args, &mut i, "--simulator-version")?.to_owned());
            }
            "--seed" => {
                let raw = next_val(args, &mut i, "--seed")?;
                seed = raw
                    .parse()
                    .map_err(|_| format!("invalid integer `{raw}` for `--seed`"))?;
            }
            "--epochs" => {
                epochs = Some(parse_usize_pos(
                    next_val(args, &mut i, "--epochs")?,
                    "--epochs",
                )?);
            }
            "--hidden" => {
                hidden = Some(parse_usize_pos(
                    next_val(args, &mut i, "--hidden")?,
                    "--hidden",
                )?);
            }
            "--batch-size" => {
                batch_size = Some(parse_usize_pos(
                    next_val(args, &mut i, "--batch-size")?,
                    "--batch-size",
                )?);
            }
            "--json" => json = true,
            other => return Err(format!("unexpected argument `{other}` for `sbi fit`")),
        }
        i += 1;
    }
    Ok(SbiFitArgs {
        data: data
            .ok_or_else(|| "missing required `--data <train.json>` for `sbi fit`".to_owned())?,
        out: out.ok_or_else(|| {
            "missing required `--out <model.numsbi.json>` for `sbi fit`".to_owned()
        })?,
        schema,
        model_id,
        artifact_id,
        simulator_version,
        seed,
        epochs,
        hidden,
        batch_size,
        json,
    })
}

fn parse_verify(args: &[String]) -> Result<SbiVerifyArgs, String> {
    let mut artifact: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--artifact" => {
                artifact = Some(PathBuf::from(next_val(args, &mut i, "--artifact")?));
            }
            other if !other.starts_with('-') && artifact.is_none() => {
                artifact = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument `{other}` for `sbi verify`")),
        }
        i += 1;
    }
    Ok(SbiVerifyArgs {
        artifact: artifact.ok_or_else(|| {
            "missing artifact path `<model.numsbi.json>` for `sbi verify`".to_owned()
        })?,
        json,
    })
}

fn parse_sample(args: &[String]) -> Result<SbiSampleArgs, String> {
    let mut artifact: Option<PathBuf> = None;
    let mut obs: Option<PathBuf> = None;
    let mut draws: usize = 1000;
    let mut seed: u64 = 1;
    let mut prior_shift: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--artifact" => artifact = Some(PathBuf::from(next_val(args, &mut i, "--artifact")?)),
            "--obs" => obs = Some(PathBuf::from(next_val(args, &mut i, "--obs")?)),
            "--draws" => {
                draws = parse_usize_pos(next_val(args, &mut i, "--draws")?, "--draws")?;
            }
            "--seed" => {
                let raw = next_val(args, &mut i, "--seed")?;
                seed = raw
                    .parse()
                    .map_err(|_| format!("invalid integer `{raw}` for `--seed`"))?;
            }
            "--prior-shift" => {
                prior_shift = Some(PathBuf::from(next_val(args, &mut i, "--prior-shift")?));
            }
            "--out" | "-o" => out = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--json" => json = true,
            other if !other.starts_with('-') && artifact.is_none() => {
                artifact = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument `{other}` for `sbi sample`")),
        }
        i += 1;
    }
    Ok(SbiSampleArgs {
        artifact: artifact.ok_or_else(|| {
            "missing artifact path `<model.numsbi.json>` for `sbi sample`".to_owned()
        })?,
        obs: obs
            .ok_or_else(|| "missing required `--obs <obs.json>` for `sbi sample`".to_owned())?,
        draws,
        seed,
        prior_shift,
        out,
        json,
    })
}

fn parse_log_prob(args: &[String]) -> Result<SbiLogProbArgs, String> {
    let mut artifact: Option<PathBuf> = None;
    let mut obs: Option<PathBuf> = None;
    let mut theta: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--artifact" => artifact = Some(PathBuf::from(next_val(args, &mut i, "--artifact")?)),
            "--obs" => obs = Some(PathBuf::from(next_val(args, &mut i, "--obs")?)),
            "--theta" => theta = Some(PathBuf::from(next_val(args, &mut i, "--theta")?)),
            "--json" => json = true,
            other if !other.starts_with('-') && artifact.is_none() => {
                artifact = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument `{other}` for `sbi log-prob`")),
        }
        i += 1;
    }
    Ok(SbiLogProbArgs {
        artifact: artifact.ok_or_else(|| {
            "missing artifact path `<model.numsbi.json>` for `sbi log-prob`".to_owned()
        })?,
        obs: obs
            .ok_or_else(|| "missing required `--obs <obs.json>` for `sbi log-prob`".to_owned())?,
        theta: theta.ok_or_else(|| {
            "missing required `--theta <theta.json>` for `sbi log-prob`".to_owned()
        })?,
        json,
    })
}

fn parse_compare(args: &[String]) -> Result<SbiCompareArgs, String> {
    let mut data: Option<PathBuf> = None;
    let mut obs: Option<PathBuf> = None;
    let mut schema: Option<SbiSchemaFlag> = None;
    let mut alpha_ood: f64 = 0.05;
    let mut seed: u64 = 42;
    let mut epochs: Option<usize> = None;
    let mut hidden: Option<usize> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data = Some(PathBuf::from(next_val(args, &mut i, "--data")?)),
            "--obs" => obs = Some(PathBuf::from(next_val(args, &mut i, "--obs")?)),
            "--schema" => schema = Some(parse_schema_str(next_val(args, &mut i, "--schema")?)?),
            "--alpha-ood" => {
                let raw = next_val(args, &mut i, "--alpha-ood")?;
                alpha_ood = raw
                    .parse()
                    .map_err(|_| format!("invalid float `{raw}` for `--alpha-ood`"))?;
                if !alpha_ood.is_finite() || !(0.0..1.0).contains(&alpha_ood) {
                    return Err("`--alpha-ood` must be finite in [0, 1)".to_owned());
                }
            }
            "--seed" => {
                let raw = next_val(args, &mut i, "--seed")?;
                seed = raw
                    .parse()
                    .map_err(|_| format!("invalid integer `{raw}` for `--seed`"))?;
            }
            "--epochs" => {
                epochs = Some(parse_usize_pos(
                    next_val(args, &mut i, "--epochs")?,
                    "--epochs",
                )?);
            }
            "--hidden" => {
                hidden = Some(parse_usize_pos(
                    next_val(args, &mut i, "--hidden")?,
                    "--hidden",
                )?);
            }
            "--json" => json = true,
            other => return Err(format!("unexpected argument `{other}` for `sbi compare`")),
        }
        i += 1;
    }
    Ok(SbiCompareArgs {
        data: data.ok_or_else(|| {
            "missing required `--data <models.json>` for `sbi compare`".to_owned()
        })?,
        obs: obs
            .ok_or_else(|| "missing required `--obs <obs.json>` for `sbi compare`".to_owned())?,
        schema,
        alpha_ood,
        seed,
        epochs,
        hidden,
        json,
    })
}

fn parse_diagnose(args: &[String]) -> Result<SbiDiagnoseArgs, String> {
    let mut artifact: Option<PathBuf> = None;
    let mut obs: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--artifact" => artifact = Some(PathBuf::from(next_val(args, &mut i, "--artifact")?)),
            "--obs" => obs = Some(PathBuf::from(next_val(args, &mut i, "--obs")?)),
            "--json" => json = true,
            other if !other.starts_with('-') && artifact.is_none() => {
                artifact = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument `{other}` for `sbi diagnose`")),
        }
        i += 1;
    }
    Ok(SbiDiagnoseArgs {
        artifact: artifact.ok_or_else(|| {
            "missing artifact path `<model.numsbi.json>` for `sbi diagnose`".to_owned()
        })?,
        obs,
        json,
    })
}

fn parse_verify_policy(args: &[String]) -> Result<SbiVerifyPolicyArgs, String> {
    let mut policy: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--policy" => policy = Some(PathBuf::from(next_val(args, &mut i, "--policy")?)),
            "--json" => json = true,
            other if !other.starts_with('-') && policy.is_none() => {
                policy = Some(PathBuf::from(other));
            }
            other => {
                return Err(format!(
                    "unexpected argument `{other}` for `sbi verify-policy`"
                ));
            }
        }
        i += 1;
    }
    Ok(SbiVerifyPolicyArgs {
        policy: policy.ok_or_else(|| {
            "missing policy path `<policy.json>` for `sbi verify-policy`".to_owned()
        })?,
        json,
    })
}

fn parse_escalate(args: &[String]) -> Result<SbiEscalateArgs, String> {
    let mut input: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "--data" => {
                let flag = args[i].as_str();
                input = Some(PathBuf::from(next_val(args, &mut i, flag)?));
            }
            "--out" | "-o" => out = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--json" => json = true,
            other if !other.starts_with('-') && input.is_none() => {
                input = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument `{other}` for `sbi escalate`")),
        }
        i += 1;
    }
    Ok(SbiEscalateArgs {
        input: input.ok_or_else(|| {
            "missing required `--input <escalation_inputs.json>` for `sbi escalate`".to_owned()
        })?,
        out,
        json,
    })
}

/// Dispatch a parsed `numenomics sbi` command.
pub(crate) fn cmd_sbi(args: &SbiArgs) -> Result<String, String> {
    match &args.action {
        SbiAction::Fit(a) => cmd_fit(a),
        SbiAction::Verify(a) => cmd_verify(a),
        SbiAction::Sample(a) => cmd_sample(a),
        SbiAction::LogProb(a) => cmd_log_prob(a),
        SbiAction::Compare(a) => cmd_compare(a),
        SbiAction::Diagnose(a) => cmd_diagnose(a),
        SbiAction::VerifyPolicy(a) => cmd_verify_policy(a),
        SbiAction::Escalate(a) => cmd_escalate(a),
    }
}

fn read_json_file(path: &Path, label: &str) -> Result<Value, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {label} `{}`: {e}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|e| format!("invalid JSON in {label} `{}`: {e}", path.display()))
}

fn parse_finite_f64(val: &Value, context: &str) -> Result<f64, String> {
    let x = val
        .as_f64()
        .ok_or_else(|| format!("expected finite number at {context}"))?;
    if !x.is_finite() {
        return Err(format!("non-finite number at {context}"));
    }
    Ok(x)
}

fn parse_matrix_2d(val: &Value, label: &str) -> Result<(Vec<f64>, usize, usize), String> {
    let rows = val
        .as_array()
        .ok_or_else(|| format!("expected JSON array of rows for `{label}`"))?;
    if rows.is_empty() {
        return Err(format!("`{label}` must be non-empty"));
    }
    let first = rows[0]
        .as_array()
        .ok_or_else(|| format!("expected 2D JSON array for `{label}`"))?;
    let ncols = first.len();
    if ncols == 0 {
        return Err(format!("`{label}` rows must have >= 1 column"));
    }
    let mut flat = Vec::with_capacity(rows.len().saturating_mul(ncols));
    for (r, row_v) in rows.iter().enumerate() {
        let row = row_v
            .as_array()
            .ok_or_else(|| format!("`{label}[{r}]` must be an array"))?;
        if row.len() != ncols {
            return Err(format!(
                "`{label}[{r}]` has {} columns, expected {ncols}",
                row.len()
            ));
        }
        for (c, cell) in row.iter().enumerate() {
            flat.push(parse_finite_f64(cell, &format!("{label}[{r}][{c}]"))?);
        }
    }
    Ok((flat, rows.len(), ncols))
}

fn parse_ragged_3d(
    val: &Value,
    label: &str,
) -> Result<(Vec<f64>, Vec<usize>, usize, usize), String> {
    let obs_list = val
        .as_array()
        .ok_or_else(|| format!("expected JSON array of ragged observations for `{label}`"))?;
    if obs_list.is_empty() {
        return Err(format!("`{label}` must be non-empty"));
    }
    let mut flat = Vec::new();
    let mut offsets = Vec::with_capacity(obs_list.len() + 1);
    offsets.push(0_usize);
    let mut item_dim: Option<usize> = None;
    for (i, obs_v) in obs_list.iter().enumerate() {
        let items = obs_v
            .as_array()
            .ok_or_else(|| format!("`{label}[{i}]` must be an array of items"))?;
        if items.is_empty() {
            return Err(format!("`{label}[{i}]` must contain at least 1 item"));
        }
        for (t, item_v) in items.iter().enumerate() {
            let coords = item_v
                .as_array()
                .ok_or_else(|| format!("`{label}[{i}][{t}]` must be an array of coordinates"))?;
            if coords.is_empty() {
                return Err(format!("`{label}[{i}][{t}]` must have >= 1 coordinate"));
            }
            match item_dim {
                Some(d) if d != coords.len() => {
                    return Err(format!(
                        "`{label}[{i}][{t}]` has width {}, expected {d}",
                        coords.len()
                    ));
                }
                None => item_dim = Some(coords.len()),
                _ => {}
            }
            for (c, cell) in coords.iter().enumerate() {
                flat.push(parse_finite_f64(cell, &format!("{label}[{i}][{t}][{c}]"))?);
            }
        }
        let next = offsets
            .last()
            .copied()
            .unwrap_or(0)
            .checked_add(items.len())
            .ok_or_else(|| format!("`{label}` item count overflow"))?;
        offsets.push(next);
    }
    let d_item = item_dim.ok_or_else(|| format!("`{label}` has no items"))?;
    Ok((flat, offsets, obs_list.len(), d_item))
}

fn parse_supports(val: &Value, d_theta: usize) -> Result<Vec<ParamSupport>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "`supports` must be a JSON array".to_owned())?;
    if arr.len() != d_theta {
        return Err(format!(
            "`supports` length {} does not match theta dimension {d_theta}",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(d_theta);
    for (j, item) in arr.iter().enumerate() {
        let sup = if let Some(s) = item.as_str() {
            if s.eq_ignore_ascii_case("unbounded") {
                ParamSupport::Unbounded
            } else {
                return Err(format!("unknown support tag `{s}` at supports[{j}]"));
            }
        } else if let Some(obj) = item.as_object() {
            let has_bounded = obj.contains_key("bounded");
            let has_lower = obj.contains_key("lower");
            let has_upper = obj.contains_key("upper");
            let known_count =
                usize::from(has_bounded) + usize::from(has_lower) + usize::from(has_upper);
            if known_count != obj.len() || known_count == 0 {
                return Err(format!(
                    "unsupported or unknown keys in supports[{j}] (expected bounded, lower, upper, or lower+upper)"
                ));
            }
            if has_bounded && (has_lower || has_upper) {
                return Err(format!(
                    "ambiguous support object at supports[{j}]: `bounded` cannot be combined with `lower`/`upper`"
                ));
            }
            if let Some(b) = obj.get("bounded") {
                let pair = b
                    .as_array()
                    .ok_or_else(|| format!("`supports[{j}].bounded` must be [lo, hi]"))?;
                if pair.len() != 2 {
                    return Err(format!("`supports[{j}].bounded` must have length 2"));
                }
                ParamSupport::Bounded {
                    lo: parse_finite_f64(&pair[0], &format!("supports[{j}].bounded[0]"))?,
                    hi: parse_finite_f64(&pair[1], &format!("supports[{j}].bounded[1]"))?,
                }
            } else if let (Some(lo), Some(hi)) = (obj.get("lower"), obj.get("upper")) {
                ParamSupport::Bounded {
                    lo: parse_finite_f64(lo, &format!("supports[{j}].lower"))?,
                    hi: parse_finite_f64(hi, &format!("supports[{j}].upper"))?,
                }
            } else if let Some(lo) = obj.get("lower") {
                ParamSupport::LowerBounded {
                    lo: parse_finite_f64(lo, &format!("supports[{j}].lower"))?,
                }
            } else if let Some(hi) = obj.get("upper") {
                ParamSupport::UpperBounded {
                    hi: parse_finite_f64(hi, &format!("supports[{j}].upper"))?,
                }
            } else {
                unreachable!()
            }
        } else {
            return Err(format!(
                "invalid entry at supports[{j}] (expected \"unbounded\" or {{bounded|lower|upper}})"
            ));
        };
        sup.validate()
            .map_err(|e| format!("invalid support at supports[{j}]: {e}"))?;
        out.push(sup);
    }
    Ok(out)
}

fn infer_schema_flag(
    doc: &Value,
    cli_override: Option<SbiSchemaFlag>,
) -> Result<SbiSchemaFlag, String> {
    if let Some(flag) = cli_override {
        return Ok(flag);
    }
    if let Some(raw) = doc.get("schema").and_then(Value::as_str) {
        return parse_schema_str(raw);
    }
    // Infer dense vs ragged from nesting depth of `y[0][0]`
    if let Some(y0) = doc
        .get("y")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        && let Some(first_elem) = y0.as_array().and_then(|a| a.first())
        && first_elem.is_array()
    {
        return Ok(SbiSchemaFlag::ExchangeableSet);
    }
    Ok(SbiSchemaFlag::Dense)
}

/// Encode a float preserving extended non-finite values via `portfolio::ext_f64` tags
/// (`"inf"`, `"-inf"`, `"nan"`) rather than silently collapsing them to JSON `null`.
fn json_ext_f64(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else if v.is_nan() {
        json!("nan")
    } else if v.is_sign_positive() {
        json!("inf")
    } else {
        json!("-inf")
    }
}

fn load_artifact_checked(path: &Path) -> Result<NumsbiArtifactV1, (&'static str, String)> {
    let text = fs::read_to_string(path).map_err(|e| {
        (
            "NUMSBI_IO_ERROR",
            format!("failed to read artifact `{}`: {e}", path.display()),
        )
    })?;
    serde_json::from_str(&text).map_err(|e| {
        (
            "NUMSBI_INVALID_JSON",
            format!(
                "failed to parse `.numsbi/v1` JSON `{}`: {e}",
                path.display()
            ),
        )
    })
}

fn load_artifact_raw(path: &Path) -> Result<NumsbiArtifactV1, String> {
    load_artifact_checked(path).map_err(|(_, msg)| msg)
}

fn split_error_code(err: &SbiError) -> (String, String) {
    let msg = err.to_string();
    let body = msg
        .strip_prefix("invalid SBI configuration: ")
        .unwrap_or(&msg);
    if let Some((code, rest)) = body.split_once(": ")
        && code.starts_with("NUMSBI_")
    {
        return (code.to_owned(), rest.to_owned());
    }
    ("NUMSBI_CONTRACT_VIOLATION".to_owned(), msg)
}

fn payload_kind_label(payload: &ArtifactPayloadV1) -> &'static str {
    match payload {
        ArtifactPayloadV1::Prism(_) => "Prism",
        ArtifactPayloadV1::GraphIr(_) => "GraphIr",
    }
}

enum LoadedPosterior<'a> {
    Prism(&'a PrismArtifact),
    GraphIrDense {
        ir: &'a TypedGraphIrArtifact,
        posterior: Box<ExportedDensePosterior>,
    },
    GraphIrStructured {
        ir: &'a TypedGraphIrArtifact,
        posterior: Box<ExportedStructuredPosterior>,
    },
}

fn load_verified_posterior(artifact: &NumsbiArtifactV1) -> Result<LoadedPosterior<'_>, String> {
    artifact
        .verify_contract()
        .map_err(|e| format!("artifact failed `.numsbi/v1` contract verification: {e}"))?;
    match &artifact.payload {
        ArtifactPayloadV1::Prism(prism) => Ok(LoadedPosterior::Prism(prism)),
        ArtifactPayloadV1::GraphIr(ir) => {
            let raw: Value = serde_json::from_str(&ir.config_json).map_err(|e| {
                format!("NUMSBI_UNSUPPORTED_PAYLOAD: failed to parse GraphIr `config_json`: {e}")
            })?;
            if raw.get("encoder").is_some() {
                let posterior: ExportedStructuredPosterior =
                    serde_json::from_str(&ir.config_json).map_err(|e| {
                        format!(
                            "NUMSBI_UNSUPPORTED_PAYLOAD: failed to decode structured GraphIr snapshot from `config_json`: {e}"
                        )
                    })?;
                if posterior.param_dim != ir.param_dim {
                    return Err(format!(
                        "NUMSBI_UNSUPPORTED_PAYLOAD: GraphIr config param_dim {} does not match header param_dim {}",
                        posterior.param_dim, ir.param_dim
                    ));
                }
                posterior
                    .validate()
                    .map_err(|e| format!("invalid structured GraphIr posterior snapshot: {e}"))?;
                Ok(LoadedPosterior::GraphIrStructured {
                    ir,
                    posterior: Box::new(posterior),
                })
            } else {
                let posterior: ExportedDensePosterior =
                    serde_json::from_str(&ir.config_json).map_err(|e| {
                        format!(
                            "NUMSBI_UNSUPPORTED_PAYLOAD: failed to decode dense GraphIr snapshot from `config_json`: {e}"
                        )
                    })?;
                if posterior.param_dim != ir.param_dim {
                    return Err(format!(
                        "NUMSBI_UNSUPPORTED_PAYLOAD: GraphIr config param_dim {} does not match header param_dim {}",
                        posterior.param_dim, ir.param_dim
                    ));
                }
                posterior
                    .validate()
                    .map_err(|e| format!("invalid GraphIr posterior snapshot: {e}"))?;
                Ok(LoadedPosterior::GraphIrDense {
                    ir,
                    posterior: Box::new(posterior),
                })
            }
        }
    }
}

fn ragged_flat_to_rows(flat: &[f64], n_items: usize, width: usize) -> Vec<Vec<f64>> {
    (0..n_items)
        .map(|i| flat[i * width..(i + 1) * width].to_vec())
        .collect()
}

fn parse_obs_for_schema(obs_val: &Value, schema: &ObservationSchema) -> Result<ParsedObs, String> {
    let inner = obs_val.get("y").unwrap_or(obs_val);
    match *schema {
        ObservationSchema::DenseVector { dim } => {
            let arr = inner
                .as_array()
                .ok_or_else(|| "expected JSON array for dense observation `y`".to_owned())?;
            if arr.len() != dim {
                return Err(format!(
                    "dense observation length {} does not match artifact dim {dim}",
                    arr.len()
                ));
            }
            let mut y = Vec::with_capacity(dim);
            for (j, cell) in arr.iter().enumerate() {
                y.push(parse_finite_f64(cell, &format!("y[{j}]"))?);
            }
            Ok(ParsedObs::Dense(y))
        }
        ObservationSchema::ExchangeableSet { item_dim }
        | ObservationSchema::NestedSet { item_dim }
        | ObservationSchema::Sequence1D { channels: item_dim } => {
            let (flat, n_items, width) = parse_matrix_2d(inner, "y")?;
            if width != item_dim {
                return Err(format!(
                    "ragged observation item width {width} does not match artifact width {item_dim}"
                ));
            }
            Ok(ParsedObs::Ragged { flat, n_items })
        }
    }
}

enum ParsedObs {
    Dense(Vec<f64>),
    Ragged { flat: Vec<f64>, n_items: usize },
}

fn condition_prism<'a>(
    prism: &'a PrismArtifact,
    obs: &ParsedObs,
) -> Result<numenomics_sbi::prism::ConditionedPrism<'a>, String> {
    match obs {
        ParsedObs::Dense(y) => prism
            .condition_dense(y)
            .map_err(|e| format!("failed to condition dense observation: {e}")),
        ParsedObs::Ragged { flat, n_items } => prism
            .condition_ragged(flat, *n_items)
            .map_err(|e| format!("failed to condition ragged observation: {e}")),
    }
}

fn summarize_draws(draws: &[Vec<f64>], d_theta: usize) -> Vec<Value> {
    let n = draws.len();
    let mut out = Vec::with_capacity(d_theta);
    for j in 0..d_theta {
        let mut col: Vec<f64> = draws.iter().map(|row| row[j]).collect();
        let mean = col.iter().sum::<f64>() / (n.max(1) as f64);
        let var = if n > 1 {
            col.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / ((n - 1) as f64)
        } else {
            0.0
        };
        col.sort_by(f64::total_cmp);
        let q05 = quantile_sorted(&col, 0.05);
        let q50 = quantile_sorted(&col, 0.50);
        let q95 = quantile_sorted(&col, 0.95);
        out.push(json!({
            "dim": j,
            "mean": mean,
            "sd": var.sqrt(),
            "q05": q05,
            "q50": q50,
            "q95": q95,
        }));
    }
    out
}

fn cmd_fit(args: &SbiFitArgs) -> Result<String, String> {
    let doc = read_json_file(&args.data, "training dataset")?;
    let theta_val = doc
        .get("theta")
        .ok_or_else(|| "training dataset JSON missing required field `theta`".to_owned())?;
    let y_val = doc
        .get("y")
        .ok_or_else(|| "training dataset JSON missing required field `y`".to_owned())?;
    let (thetas, n_theta, d_theta) = parse_matrix_2d(theta_val, "theta")?;
    let supports = match doc.get("supports") {
        Some(sv) if !sv.is_null() => Some(parse_supports(sv, d_theta)?),
        _ => None,
    };

    let mut cfg = PrismConfig {
        seed: args.seed,
        ..PrismConfig::default()
    };
    if let Some(ep) = args.epochs {
        cfg.max_epochs = Some(ep);
    }
    if let Some(hd) = args.hidden {
        cfg.hidden_dim = Some(hd);
    }
    if let Some(bs) = args.batch_size {
        cfg.batch_size = bs;
    }

    let schema_flag = infer_schema_flag(&doc, args.schema)?;
    let prism = match schema_flag {
        SbiSchemaFlag::Dense => {
            let (ys, n_y, d_y) = parse_matrix_2d(y_val, "y")?;
            if n_y != n_theta {
                return Err(format!(
                    "row count mismatch: theta has {n_theta} rows, y has {n_y} rows"
                ));
            }
            Prism::fit_dense(&ys, n_theta, d_y, &thetas, d_theta, supports, &cfg)
                .map_err(|e| format!("Prism dense fit failed: {e}"))?
        }
        SbiSchemaFlag::ExchangeableSet | SbiSchemaFlag::NestedSet | SbiSchemaFlag::Sequence1D => {
            let (flat_y, offsets, n_y, item_dim) = parse_ragged_3d(y_val, "y")?;
            if n_y != n_theta {
                return Err(format!(
                    "observation count mismatch: theta has {n_theta} rows, y has {n_y} observations"
                ));
            }
            let obs_schema = match schema_flag {
                SbiSchemaFlag::ExchangeableSet => ObservationSchema::ExchangeableSet { item_dim },
                SbiSchemaFlag::NestedSet => ObservationSchema::NestedSet { item_dim },
                SbiSchemaFlag::Sequence1D => ObservationSchema::Sequence1D { channels: item_dim },
                SbiSchemaFlag::Dense => unreachable!(),
            };
            Prism::fit_ragged(
                obs_schema, &flat_y, &offsets, &thetas, d_theta, supports, &cfg,
            )
            .map_err(|e| format!("Prism ragged fit failed: {e}"))?
        }
    };

    let stem = args
        .out
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("prism_model");
    let artifact_id = args
        .artifact_id
        .as_deref()
        .unwrap_or(stem)
        .trim()
        .to_owned();
    let model_id = args.model_id.as_deref().unwrap_or(stem).trim().to_owned();
    let simulator_version = args
        .simulator_version
        .as_deref()
        .unwrap_or(concat!("numenomics-cli/", env!("CARGO_PKG_VERSION")))
        .trim()
        .to_owned();
    if artifact_id.is_empty() || model_id.is_empty() || simulator_version.is_empty() {
        return Err(
            "provenance fields `artifact_id`, `model_id`, and `simulator_version` must be non-empty"
                .to_owned(),
        );
    }

    let summary = prism.summary().clone();
    let schema_desc = format!("{:?}", prism.schema());
    let wrapped = NumsbiArtifactV1 {
        provenance: NumsbiProvenanceV1 {
            schema: NUMSBI_SCHEMA_V1.to_owned(),
            artifact_id: artifact_id.clone(),
            model_id: model_id.clone(),
            simulator_version,
            backend: TrainBackendKind::CpuF64,
            arch: GpuArchTier::CpuOnly,
            precision: TrainPrecisionMode::IeeeF64,
            burn_ge_023: false,
            cuda_tf32_opt_out: false,
            shared_autotune_cache: false,
            capability: ArtifactCapability::NormalizedPosterior,
            support_charts_fitted_in_f64: true,
            calibration_computed_in_f64: true,
            parity_evidence: ParityEvidence::CpuNative,
            grad_receipt: GradParityReceipt {
                driver_build_id: "cpu-f64".to_owned(),
                op_families_checked: false,
                full_batch_checked: false,
                n_nonfinite: 0,
                max_rel_err: 0.0,
            },
        },
        payload: ArtifactPayloadV1::Prism(Box::new(prism)),
    };
    wrapped
        .verify_contract()
        .map_err(|e| format!("fitted artifact failed `.numsbi/v1` self-verification: {e}"))?;

    let bytes = serde_json::to_vec_pretty(&wrapped)
        .map_err(|e| format!("failed to serialize `.numsbi/v1` artifact: {e}"))?;
    write_atomic(&args.out, ".numsbi_tmp", &bytes)
        .map_err(|e| format!("failed to write artifact `{}`: {e}", args.out.display()))?;

    if args.json {
        let out_doc = json!({
            "ok": true,
            "artifact_path": args.out.display().to_string(),
            "schema": NUMSBI_SCHEMA_V1,
            "artifact_id": artifact_id,
            "model_id": model_id,
            "observation_schema": schema_desc,
            "capability": "NormalizedPosterior",
            "param_dim": summary.d_theta,
            "summary_dim": summary.summary_dim,
            "n_total": summary.n_total,
            "n_train": summary.n_train,
            "n_selection": summary.n_selection,
            "n_calibration": summary.n_calibration,
            "active_members": summary.active_members,
            "member_weights": summary.member_weights,
            "cal_mean_log_prob": json_ext_f64(summary.calibration.cal_mean_log_prob),
            "cal_energy_score": json_ext_f64(summary.calibration.cal_energy_score),
            "conformal_hpd_threshold": json_ext_f64(summary.calibration.conformal_hpd_threshold),
        });
        serde_json::to_string_pretty(&out_doc).map_err(|e| e.to_string())
    } else {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Fitted verified `.numsbi/v1` Prism artifact -> {}",
            args.out.display()
        );
        let _ = writeln!(
            out,
            "  artifact_id: {artifact_id} | model_id: {model_id} | capability: NormalizedPosterior"
        );
        let _ = writeln!(
            out,
            "  dim: {} | schema: {} | splits (train/sel/cal): {}/{}/{}",
            summary.d_theta,
            schema_desc,
            summary.n_train,
            summary.n_selection,
            summary.n_calibration
        );
        let _ = writeln!(
            out,
            "  cal_mean_log_prob: {:.4} | cal_energy_score: {:.4} | conformal_hpd_threshold: {:.4}",
            summary.calibration.cal_mean_log_prob,
            summary.calibration.cal_energy_score,
            summary.calibration.conformal_hpd_threshold
        );
        Ok(out)
    }
}

fn validate_graph_ir_config_for_verify(
    ir: &TypedGraphIrArtifact,
) -> Result<(), numenomics_sbi::SbiError> {
    let raw: Value = serde_json::from_str(&ir.config_json).map_err(|e| {
        numenomics_sbi::SbiError::InvalidConfig {
            detail: format!("NUMSBI_INVALID_GRAPH_IR_CONFIG: invalid config_json: {e}"),
        }
    })?;
    let Some(obj) = raw.as_object() else {
        return Err(numenomics_sbi::SbiError::InvalidConfig {
            detail: "NUMSBI_INVALID_GRAPH_IR_CONFIG: config_json must be a JSON object".to_owned(),
        });
    };

    let has_encoder = obj.contains_key("encoder");
    let has_tarflow = obj.contains_key("tarflow");
    let has_spectral = obj.contains_key("spectral_multiscale");
    let has_dense_keys = obj.contains_key("flow")
        || obj.contains_key("stage0")
        || obj.contains_key("bounds")
        || obj.contains_key("scaler");

    // Reject non-object discriminator injections (e.g. `"encoder": null` appended to a corrupt
    // dense posterior to bypass validation) and reject ambiguous mixed-schema payloads.
    let n_special = usize::from(has_encoder) + usize::from(has_tarflow) + usize::from(has_spectral);
    if n_special > 1 {
        return Err(numenomics_sbi::SbiError::InvalidConfig {
            detail: "NUMSBI_INVALID_GRAPH_IR_CONFIG: ambiguous mixed GraphIr schema keys"
                .to_owned(),
        });
    }
    if has_tarflow || has_spectral {
        let key = if has_tarflow {
            "tarflow"
        } else {
            "spectral_multiscale"
        };
        if !obj.get(key).is_some_and(Value::is_object) || obj.contains_key("flow") {
            return Err(numenomics_sbi::SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_INVALID_GRAPH_IR_CONFIG: invalid or mixed `{key}` GraphIr schema"
                ),
            });
        }
        let Some(pd) = obj.get("param_dim").and_then(Value::as_u64) else {
            return Err(numenomics_sbi::SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_INVALID_GRAPH_IR_CONFIG: `{key}` snapshot requires integer param_dim"
                ),
            });
        };
        if pd != ir.param_dim as u64 {
            return Err(numenomics_sbi::SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_INVALID_GRAPH_IR_CONFIG: config param_dim {pd} != header param_dim {}",
                    ir.param_dim
                ),
            });
        }
        return Ok(());
    }
    if has_encoder {
        // Validate embedded structured GraphIr posterior snapshots strictly via ExportedStructuredPosterior.
        let posterior: ExportedStructuredPosterior =
            serde_json::from_str(&ir.config_json).map_err(|e| SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_INVALID_GRAPH_IR_CONFIG: failed to decode ExportedStructuredPosterior: {e}"
                ),
            })?;
        if posterior.param_dim != ir.param_dim {
            return Err(SbiError::InvalidConfig {
                detail: format!(
                    "NUMSBI_INVALID_GRAPH_IR_CONFIG: config param_dim {} != header param_dim {}",
                    posterior.param_dim, ir.param_dim
                ),
            });
        }
        return posterior.validate().map_err(|e| SbiError::InvalidConfig {
            detail: format!("NUMSBI_INVALID_GRAPH_IR_CONFIG: {e}"),
        });
    }

    // Preserve compatibility with generic metadata-only GraphIr contract artifacts (`{}` or
    // `{"blocks": 2}` used across FFI/Python verification suites) when no embedded posterior
    // snapshot fields are present.
    if !has_dense_keys {
        return Ok(());
    }

    // Validate embedded dense GraphIr posterior snapshots strictly during `sbi verify`.
    let posterior: ExportedDensePosterior = serde_json::from_str(&ir.config_json).map_err(|e| {
        numenomics_sbi::SbiError::InvalidConfig {
            detail: format!(
                "NUMSBI_INVALID_GRAPH_IR_CONFIG: failed to decode ExportedDensePosterior: {e}"
            ),
        }
    })?;
    if posterior.param_dim != ir.param_dim {
        return Err(numenomics_sbi::SbiError::InvalidConfig {
            detail: format!(
                "NUMSBI_INVALID_GRAPH_IR_CONFIG: config param_dim {} != header param_dim {}",
                posterior.param_dim, ir.param_dim
            ),
        });
    }
    posterior
        .validate()
        .map_err(|e| numenomics_sbi::SbiError::InvalidConfig {
            detail: format!("NUMSBI_INVALID_GRAPH_IR_CONFIG: {e}"),
        })
}

fn cmd_verify(args: &SbiVerifyArgs) -> Result<String, String> {
    let artifact = match load_artifact_checked(&args.artifact) {
        Ok(a) => a,
        Err((code, message)) => {
            if args.json {
                let doc = json!({
                    "status": "REJECTED",
                    "schema": Value::Null,
                    "artifact_id": Value::Null,
                    "model_id": Value::Null,
                    "payload_kind": Value::Null,
                    "capability": Value::Null,
                    "backend": Value::Null,
                    "arch": Value::Null,
                    "precision": Value::Null,
                    "errors": [{
                        "code": code,
                        "message": message,
                    }],
                });
                return Err(serde_json::to_string_pretty(&doc).unwrap_or(message));
            }
            return Err(format!(
                "REJECTED `{}`: [{code}] {message}",
                args.artifact.display()
            ));
        }
    };
    let p = &artifact.provenance;
    let payload_kind = payload_kind_label(&artifact.payload);
    let verify_result = artifact.verify_contract().and_then(|()| {
        if let ArtifactPayloadV1::GraphIr(ir) = &artifact.payload {
            validate_graph_ir_config_for_verify(ir)?;
        }
        Ok(())
    });
    match verify_result {
        Ok(()) => {
            if args.json {
                let doc = json!({
                    "status": "ACCEPTED",
                    "schema": p.schema,
                    "artifact_id": p.artifact_id,
                    "model_id": p.model_id,
                    "payload_kind": payload_kind,
                    "capability": p.capability,
                    "backend": p.backend,
                    "arch": p.arch,
                    "precision": p.precision,
                    "errors": [],
                });
                serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
            } else {
                Ok(format!(
                    "ACCEPTED `{}` (schema={}, artifact_id={}, payload={}, capability={:?}, backend={:?}, arch={:?}, precision={:?})",
                    args.artifact.display(),
                    p.schema,
                    p.artifact_id,
                    payload_kind,
                    p.capability,
                    p.backend,
                    p.arch,
                    p.precision,
                ))
            }
        }
        Err(err) => {
            let (code, message) = split_error_code(&err);
            if args.json {
                let doc = json!({
                    "status": "REJECTED",
                    "schema": p.schema,
                    "artifact_id": p.artifact_id,
                    "model_id": p.model_id,
                    "payload_kind": payload_kind,
                    "capability": p.capability,
                    "backend": p.backend,
                    "arch": p.arch,
                    "precision": p.precision,
                    "errors": [{
                        "code": code,
                        "message": message,
                    }],
                });
                Err(serde_json::to_string_pretty(&doc).unwrap_or_else(|_| err.to_string()))
            } else {
                Err(format!(
                    "REJECTED `{}`: [{code}] {message}",
                    args.artifact.display()
                ))
            }
        }
    }
}

fn policy_reject_receipt(
    path: &Path,
    schema: &Value,
    kind: &Value,
    errors: &[Value],
    json_mode: bool,
) -> String {
    if json_mode {
        let doc = json!({
            "status": "REJECTED",
            "schema": schema,
            "kind": kind,
            "errors": errors,
        });
        serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "REJECTED".to_owned())
    } else {
        let joined = errors
            .iter()
            .map(|e| {
                format!(
                    "[{}] {}",
                    e["code"].as_str().unwrap_or("POLICY_ERROR"),
                    e["message"].as_str().unwrap_or("")
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        format!("REJECTED `{}`: {joined}", path.display())
    }
}

fn cmd_verify_policy(args: &SbiVerifyPolicyArgs) -> Result<String, String> {
    let raw = match fs::read_to_string(&args.policy) {
        Ok(s) => s,
        Err(e) => {
            return Err(policy_reject_receipt(
                &args.policy,
                &Value::Null,
                &Value::Null,
                &[json!({
                    "code": "POLICY_IO_ERROR",
                    "message": format!("failed to read policy `{}`: {e}", args.policy.display()),
                })],
                args.json,
            ));
        }
    };
    let val: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            return Err(policy_reject_receipt(
                &args.policy,
                &Value::Null,
                &Value::Null,
                &[json!({
                    "code": "POLICY_INVALID_JSON",
                    "message": format!("invalid JSON in policy `{}`: {e}", args.policy.display()),
                })],
                args.json,
            ));
        }
    };
    let schema_val = val.get("schema").cloned().unwrap_or(Value::Null);
    let kind_val = val.get("kind").cloned().unwrap_or(Value::Null);
    let Some(kind_str) = val.get("kind").and_then(Value::as_str) else {
        return Err(policy_reject_receipt(
            &args.policy,
            &schema_val,
            &kind_val,
            &[json!({
                "code": "POLICY_INVALID_KIND",
                "message": "missing or non-string `kind` (expected \"non_fm\" or \"escalation\")",
            })],
            args.json,
        ));
    };

    let violations = match kind_str {
        "non_fm" => match serde_json::from_str::<SbiNonFmPolicyV1>(&raw) {
            Ok(pol) => verify_non_fm_policy(&pol),
            Err(e) => {
                return Err(policy_reject_receipt(
                    &args.policy,
                    &schema_val,
                    &kind_val,
                    &[json!({
                        "code": "POLICY_DESERIALIZE_ERROR",
                        "message": format!("invalid `non_fm` policy descriptor: {e}"),
                    })],
                    args.json,
                ));
            }
        },
        "escalation" => match serde_json::from_str::<SbiEscalationPolicyV1>(&raw) {
            Ok(pol) => verify_escalation_policy(&pol),
            Err(e) => {
                return Err(policy_reject_receipt(
                    &args.policy,
                    &schema_val,
                    &kind_val,
                    &[json!({
                        "code": "POLICY_DESERIALIZE_ERROR",
                        "message": format!("invalid `escalation` policy descriptor: {e}"),
                    })],
                    args.json,
                ));
            }
        },
        other => {
            return Err(policy_reject_receipt(
                &args.policy,
                &schema_val,
                &kind_val,
                &[json!({
                    "code": "POLICY_INVALID_KIND",
                    "message": format!("unsupported policy kind `{other}` (expected \"non_fm\" or \"escalation\")"),
                })],
                args.json,
            ));
        }
    };

    if violations.is_empty() {
        if args.json {
            let doc = json!({
                "status": "ACCEPTED",
                "schema": schema_val,
                "kind": kind_str,
                "errors": [],
            });
            serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
        } else {
            Ok(format!(
                "ACCEPTED `{}` (schema={}, kind={kind_str})",
                args.policy.display(),
                schema_val.as_str().unwrap_or("unknown"),
            ))
        }
    } else {
        let errs: Vec<Value> = violations
            .into_iter()
            .map(|v| json!({ "code": v.code, "message": v.detail }))
            .collect();
        Err(policy_reject_receipt(
            &args.policy,
            &schema_val,
            &json!(kind_str),
            &errs,
            args.json,
        ))
    }
}

fn parse_escalation_inputs(val: &Value) -> Result<EscalationInputs, String> {
    const ALLOWED: &[&str] = &[
        "ood_rejected",
        "psis_k_hat",
        "has_explicit_likelihood",
        "transport_frozen_before_sampling",
        "target_is_heavy_tailed",
        "base_is_heavy_tailed",
        "bridge_cross_fitted",
        "tsnpe_defensive_beta",
        "require_exact_asymptotics",
    ];
    let obj = val
        .as_object()
        .ok_or_else(|| "escalation inputs must be a JSON object".to_owned())?;
    for key in obj.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            return Err(format!("unknown field `{key}` in escalation inputs"));
        }
    }
    let req_bool = |name: &str| -> Result<bool, String> {
        obj.get(name)
            .and_then(Value::as_bool)
            .ok_or_else(|| format!("missing or non-boolean required field `{name}`"))
    };
    let psis_k_hat = match obj.get("psis_k_hat") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_finite_f64(v, "psis_k_hat")?),
    };
    let tsnpe_defensive_beta = match obj.get("tsnpe_defensive_beta") {
        None | Some(Value::Null) => 0.10,
        Some(v) => parse_finite_f64(v, "tsnpe_defensive_beta")?,
    };
    let require_exact_asymptotics = match obj.get("require_exact_asymptotics") {
        None | Some(Value::Null) => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| "field `require_exact_asymptotics` must be a boolean".to_owned())?,
    };
    Ok(EscalationInputs {
        ood_rejected: req_bool("ood_rejected")?,
        psis_k_hat,
        has_explicit_likelihood: req_bool("has_explicit_likelihood")?,
        transport_frozen_before_sampling: req_bool("transport_frozen_before_sampling")?,
        target_is_heavy_tailed: req_bool("target_is_heavy_tailed")?,
        base_is_heavy_tailed: req_bool("base_is_heavy_tailed")?,
        bridge_cross_fitted: req_bool("bridge_cross_fitted")?,
        tsnpe_defensive_beta,
        require_exact_asymptotics,
    })
}

fn cmd_escalate(args: &SbiEscalateArgs) -> Result<String, String> {
    let val = read_json_file(&args.input, "escalation inputs")?;
    let inputs = parse_escalation_inputs(&val)?;
    let policy = decide_escalation_route(&inputs).map_err(|e| e.to_string())?;
    let json_text = serde_json::to_string_pretty(&policy).map_err(|e| e.to_string())?;
    if let Some(out_path) = &args.out {
        write_atomic(out_path, ".sbi_policy_tmp", json_text.as_bytes()).map_err(|e| {
            format!(
                "failed to write escalation policy `{}`: {e}",
                out_path.display()
            )
        })?;
    }
    if args.json {
        Ok(json_text)
    } else {
        Ok(format!(
            "Escalation route: {:?} (ood_rejected={}, psis_k_hat_x100={}, has_explicit_likelihood={}, tsnpe_defensive_beta_x100={})",
            policy.route,
            policy.ood_rejected,
            policy.psis_k_hat_x100,
            policy.has_explicit_likelihood,
            policy.tsnpe_defensive_beta_x100,
        ))
    }
}

fn write_draws_file(path: &Path, draws: &[Vec<f64>], log_qs: Option<&[f64]>) -> Result<(), String> {
    let is_csv = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"));
    let bytes = if is_csv {
        let d = draws.first().map_or(0, Vec::len);
        let mut buf = String::new();
        for j in 0..d {
            if j > 0 {
                buf.push(',');
            }
            let _ = write!(buf, "theta_{j}");
        }
        if log_qs.is_some() {
            if d > 0 {
                buf.push(',');
            }
            buf.push_str("log_q");
        }
        buf.push('\n');
        for (i, row) in draws.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                if j > 0 {
                    buf.push(',');
                }
                let _ = write!(buf, "{v}");
            }
            if let Some(lqs) = log_qs {
                if !row.is_empty() {
                    buf.push(',');
                }
                let _ = write!(buf, "{}", lqs[i]);
            }
            buf.push('\n');
        }
        buf.into_bytes()
    } else {
        let doc = json!({
            "draws": draws,
            "log_qs": log_qs,
        });
        serde_json::to_vec_pretty(&doc).map_err(|e| format!("failed to serialize draws: {e}"))?
    };
    write_atomic(path, ".numsbi_draws_tmp", &bytes)
        .map_err(|e| format!("failed to write draws `{}`: {e}", path.display()))
}

fn cmd_sample(args: &SbiSampleArgs) -> Result<String, String> {
    let artifact = load_artifact_raw(&args.artifact)?;
    let loaded = load_verified_posterior(&artifact)?;
    let capability = artifact.provenance.capability;

    let obs_val = read_json_file(&args.obs, "observation")?;
    let mut rng = Substream::new(args.seed, PhaseDomain::Production, 0x5342_4901, 0);

    let (param_dim, payload_kind, ood_score, is_ood, prism_cond, graph_dense, graph_structured) =
        match loaded {
            LoadedPosterior::Prism(prism) => {
                let obs = parse_obs_for_schema(&obs_val, prism.schema())?;
                let cond = condition_prism(prism, &obs)?;
                let ood = cond.ood_score();
                let flag = cond.is_ood();
                (
                    prism.dim(),
                    "Prism",
                    Some(ood),
                    Some(flag),
                    Some(cond),
                    None,
                    None,
                )
            }
            LoadedPosterior::GraphIrDense { posterior, .. } => {
                let schema = ObservationSchema::DenseVector {
                    dim: posterior.obs_dim,
                };
                let ParsedObs::Dense(y_vec) = parse_obs_for_schema(&obs_val, &schema)? else {
                    unreachable!("dense schema always yields ParsedObs::Dense");
                };
                let d = posterior.param_dim;
                (
                    d,
                    "GraphIr",
                    None,
                    None,
                    None,
                    Some((posterior, y_vec)),
                    None,
                )
            }
            LoadedPosterior::GraphIrStructured { posterior, .. } => {
                let schema = posterior.observation_schema();
                let ParsedObs::Ragged { flat, n_items } = parse_obs_for_schema(&obs_val, &schema)?
                else {
                    unreachable!("structured schema always yields ParsedObs::Ragged");
                };
                let rows = ragged_flat_to_rows(&flat, n_items, posterior.obs_dim);
                // Validate encoding eagerly so prior-shift fails closed on malformed obs
                let _ = posterior
                    .encode_structured_f64(&rows)
                    .map_err(|e| format!("GraphIr structured encoding failed: {e}"))?;
                let d = posterior.param_dim;
                (
                    d,
                    "GraphIr",
                    None,
                    None,
                    None,
                    None,
                    Some((posterior, rows)),
                )
            }
        };

    if let Some(ps_path) = &args.prior_shift {
        if capability != ArtifactCapability::NormalizedPosterior {
            return Err(
                "NUMSBI_CAPABILITY_VIOLATION: `--prior-shift` requires NormalizedPosterior; PosteriorSampler cannot run importance-weighted prior shift"
                    .to_owned(),
            );
        }
        let ps_val = read_json_file(ps_path, "prior-shift input")?;
        let cand_val = ps_val
            .get("candidates")
            .ok_or_else(|| "prior-shift JSON missing required field `candidates`".to_owned())?;
        let lr_val = ps_val
            .get("log_ratios")
            .ok_or_else(|| "prior-shift JSON missing required field `log_ratios`".to_owned())?;
        let (flat_cands, n_cands, d_cands) = parse_matrix_2d(cand_val, "candidates")?;
        if d_cands != param_dim {
            return Err(format!(
                "prior-shift candidate width {d_cands} does not match artifact dim {param_dim}"
            ));
        }
        let lr_arr = lr_val
            .as_array()
            .ok_or_else(|| "prior-shift `log_ratios` must be a JSON array".to_owned())?;
        if lr_arr.len() != n_cands {
            return Err(format!(
                "prior-shift `log_ratios` length {} does not match candidate count {n_cands}",
                lr_arr.len()
            ));
        }
        let mut log_ratios = Vec::with_capacity(n_cands);
        for (idx, v) in lr_arr.iter().enumerate() {
            if let Some(s) = v.as_str()
                && (s == "-inf" || s == "-Infinity")
            {
                log_ratios.push(f64::NEG_INFINITY);
            } else {
                log_ratios.push(parse_finite_f64(v, &format!("log_ratios[{idx}]"))?);
            }
        }
        let shifted = prior_shift_resample_from_log_ratios(
            &flat_cands,
            &log_ratios,
            n_cands,
            param_dim,
            args.draws,
            &mut rng,
        )
        .map_err(|e| format!("prior-shift resampling failed: {e}"))?;

        let log10_s = (n_cands as f64).log10();
        let k_thresh = if log10_s > 0.0 {
            (1.0 - 1.0 / log10_s).min(0.7)
        } else {
            0.0
        };
        let escalate_or_retrain = match shifted.psis_k_hat {
            Some(k) if k.is_finite() => k > k_thresh,
            _ => true,
        };
        if let Some(out_path) = &args.out {
            write_draws_file(out_path, &shifted.draws, None)?;
        }
        let summary = summarize_draws(&shifted.draws, param_dim);
        if args.json {
            let doc = json!({
                "ok": true,
                "payload_kind": payload_kind,
                "method_tier": "weighted_is_with_diagnostics",
                "n_candidates": n_cands,
                "n_draws": shifted.draws.len(),
                "ess": shifted.ess,
                "psis_k_hat": shifted.psis_k_hat,
                "k_hat_threshold": k_thresh,
                "escalate_or_retrain": escalate_or_retrain,
                "ood_score": ood_score.map(json_ext_f64),
                "is_ood": is_ood,
                "summary": summary,
                "draws": shifted.draws,
            });
            return serde_json::to_string_pretty(&doc).map_err(|e| e.to_string());
        }
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Prior-shift weighted IS resampling (payload={payload_kind}, method_tier=weighted_is_with_diagnostics, draws={}, candidates={})",
            shifted.draws.len(),
            n_cands
        );
        let _ = writeln!(
            out,
            "  ess: {:.2} | psis_k_hat: {:?} (threshold {:.3}) | escalate_or_retrain: {} | ood_score: {:?} (is_ood={:?})",
            shifted.ess, shifted.psis_k_hat, k_thresh, escalate_or_retrain, ood_score, is_ood
        );
        return Ok(out);
    }

    let (draws, opt_log_qs) = if let Some(cond) = prism_cond {
        let (draws, log_qs) = cond
            .sample(args.draws, &mut rng)
            .map_err(|e| format!("Prism sampling failed: {e}"))?;
        let opt_lqs = (capability == ArtifactCapability::NormalizedPosterior).then_some(log_qs);
        (draws, opt_lqs)
    } else if let Some((posterior, y_vec)) = graph_dense {
        let draws = posterior
            .sample_theta_f64(&y_vec, args.draws, &mut rng)
            .map_err(|e| format!("GraphIr sampling failed: {e}"))?;
        let opt_lqs = if capability == ArtifactCapability::NormalizedPosterior {
            let mut lqs = Vec::with_capacity(draws.len());
            for d in &draws {
                let lp = posterior
                    .log_prob_theta_checked_f64(d, &y_vec)
                    .map_err(|e| format!("GraphIr draw log_prob failed: {e}"))?;
                if !lp.is_finite() {
                    return Err(format!(
                        "NUMSBI_NUMERICAL_FAILURE: non-finite log_q ({lp}) on sampled draw"
                    ));
                }
                lqs.push(lp);
            }
            Some(lqs)
        } else {
            None
        };
        (draws, opt_lqs)
    } else if let Some((posterior, obs_rows)) = graph_structured {
        let draws = posterior
            .sample_structured_f64(&obs_rows, args.draws, &mut rng)
            .map_err(|e| format!("GraphIr structured sampling failed: {e}"))?;
        let opt_lqs = if capability == ArtifactCapability::NormalizedPosterior {
            let mut lqs = Vec::with_capacity(draws.len());
            for d in &draws {
                let lp = posterior
                    .log_prob_structured_checked_f64(d, &obs_rows)
                    .map_err(|e| format!("GraphIr structured draw log_prob failed: {e}"))?;
                if !lp.is_finite() {
                    return Err(format!(
                        "NUMSBI_NUMERICAL_FAILURE: non-finite log_q ({lp}) on sampled draw"
                    ));
                }
                lqs.push(lp);
            }
            Some(lqs)
        } else {
            None
        };
        (draws, opt_lqs)
    } else {
        unreachable!("one of prism_cond, graph_dense, or graph_structured is set");
    };

    if let Some(out_path) = &args.out {
        write_draws_file(out_path, &draws, opt_log_qs.as_deref())?;
    }
    let summary = summarize_draws(&draws, param_dim);
    if args.json {
        let doc = json!({
            "ok": true,
            "payload_kind": payload_kind,
            "capability": capability,
            "n_draws": draws.len(),
            "param_dim": param_dim,
            "ood_score": ood_score.map(json_ext_f64),
            "is_ood": is_ood,
            "summary": summary,
            "draws": draws,
            "log_qs": opt_log_qs,
        });
        serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
    } else {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Sampled {} draws (payload={payload_kind}, dim={param_dim}, capability={capability:?}, ood_score={ood_score:?}, is_ood={is_ood:?})",
            draws.len(),
        );
        for row in &summary {
            let _ = writeln!(
                out,
                "  theta[{}]: mean={:.4} sd={:.4} [q05={:.4}, q50={:.4}, q95={:.4}]",
                row["dim"],
                row["mean"].as_f64().unwrap_or(0.0),
                row["sd"].as_f64().unwrap_or(0.0),
                row["q05"].as_f64().unwrap_or(0.0),
                row["q50"].as_f64().unwrap_or(0.0),
                row["q95"].as_f64().unwrap_or(0.0),
            );
        }
        Ok(out)
    }
}

fn parse_theta_queries(val: &Value, d_theta: usize) -> Result<(Vec<f64>, usize), String> {
    let inner = val.get("theta").unwrap_or(val);
    let arr = inner
        .as_array()
        .ok_or_else(|| "expected JSON array for `--theta` queries".to_owned())?;
    if arr.is_empty() {
        return Err("`--theta` array must be non-empty".to_owned());
    }
    if arr[0].is_array() {
        let (flat, n, ncols) = parse_matrix_2d(inner, "theta")?;
        if ncols != d_theta {
            return Err(format!(
                "query `theta` width {ncols} does not match artifact dim {d_theta}"
            ));
        }
        Ok((flat, n))
    } else {
        if arr.len() != d_theta {
            return Err(format!(
                "query `theta` length {} does not match artifact dim {d_theta}",
                arr.len()
            ));
        }
        let mut flat = Vec::with_capacity(d_theta);
        for (j, cell) in arr.iter().enumerate() {
            flat.push(parse_finite_f64(cell, &format!("theta[{j}]"))?);
        }
        Ok((flat, 1))
    }
}

fn cmd_log_prob(args: &SbiLogProbArgs) -> Result<String, String> {
    let artifact = load_artifact_raw(&args.artifact)?;
    let loaded = load_verified_posterior(&artifact)?;
    if artifact.provenance.capability != ArtifactCapability::NormalizedPosterior {
        return Err(
            "NUMSBI_CAPABILITY_VIOLATION: artifact capability is PosteriorSampler; normalized `log-prob` requires NormalizedPosterior"
                .to_owned(),
        );
    }

    let obs_val = read_json_file(&args.obs, "observation")?;
    let theta_val = read_json_file(&args.theta, "theta queries")?;

    match loaded {
        LoadedPosterior::Prism(prism) => {
            let obs = parse_obs_for_schema(&obs_val, prism.schema())?;
            let cond = condition_prism(prism, &obs)?;

            let d = prism.dim();
            let (flat_thetas, n_q) = parse_theta_queries(&theta_val, d)?;

            // Strictly detect and reject support-boundary saturation on in-support queries
            // (matching SbiDiffRef.checkSbiScoringContract_rejects_saturation).
            let mut u_tmp = vec![0.0_f64; d];
            let mut saturation_count = 0_usize;
            let mut out_of_support_count = 0_usize;
            for i in 0..n_q {
                let th = &flat_thetas[i * d..(i + 1) * d];
                if prism.support().is_in_strict_support(th) {
                    let (lj, sat) = prism
                        .support()
                        .theta_to_u_checked(th, &mut u_tmp)
                        .map_err(|e| format!("support transform failed at query {i}: {e}"))?;
                    if sat || !lj.is_finite() {
                        saturation_count += 1;
                    }
                } else {
                    out_of_support_count += 1;
                }
            }
            if saturation_count > 0 {
                return Err(format!(
                    "NUMSBI_SUPPORT_SATURATION: {saturation_count}/{n_q} in-support query point(s) saturated the parameter support chart boundary"
                ));
            }

            let lps = cond
                .log_prob_batch(&flat_thetas, n_q)
                .map_err(|e| format!("log_prob_batch failed: {e}"))?;
            let mut in_hpd = Vec::with_capacity(n_q);
            for (i, &lp) in lps.iter().enumerate() {
                let th = &flat_thetas[i * d..(i + 1) * d];
                if !prism.support().is_in_strict_support(th) || !lp.is_finite() {
                    in_hpd.push(false);
                } else {
                    in_hpd
                        .push(cond.in_conformal_hpd_set(th).map_err(|e| {
                            format!("conformal HPD check failed at query {i}: {e}")
                        })?);
                }
            }

            if args.json {
                let lp_json: Vec<Value> = lps.iter().map(|&v| json_ext_f64(v)).collect();
                let doc = json!({
                    "ok": true,
                    "payload_kind": "Prism",
                    "capability": "NormalizedPosterior",
                    "n_queries": n_q,
                    "saturation_count": saturation_count,
                    "out_of_support_count": out_of_support_count,
                    "log_probs": lp_json,
                    "in_conformal_hpd": in_hpd,
                    "ood_score": json_ext_f64(cond.ood_score()),
                    "is_ood": cond.is_ood(),
                });
                serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
            } else {
                let mut out = String::new();
                let _ = writeln!(
                    out,
                    "Evaluated log-prob for {n_q} query point(s) (payload=Prism, saturation_count=0, out_of_support={out_of_support_count})"
                );
                for (i, (&lp, &hpd)) in lps.iter().zip(in_hpd.iter()).enumerate() {
                    let _ = writeln!(out, "  [{i}] log_q={lp:.6} | in_conformal_hpd={hpd}");
                }
                Ok(out)
            }
        }
        LoadedPosterior::GraphIrDense { posterior, .. } => {
            let schema = ObservationSchema::DenseVector {
                dim: posterior.obs_dim,
            };
            let ParsedObs::Dense(y_vec) = parse_obs_for_schema(&obs_val, &schema)? else {
                unreachable!("dense schema always yields ParsedObs::Dense");
            };
            let d = posterior.param_dim;
            let (flat_thetas, n_q) = parse_theta_queries(&theta_val, d)?;

            let mut saturation_count = 0_usize;
            let mut out_of_support_count = 0_usize;
            for i in 0..n_q {
                let th = &flat_thetas[i * d..(i + 1) * d];
                if posterior.is_in_strict_support(th) {
                    match support_forward_vec(&posterior.bounds, th, false) {
                        Some((u, ld)) if ld.is_finite() && u.iter().all(|v| v.is_finite()) => {}
                        _ => saturation_count += 1,
                    }
                } else {
                    out_of_support_count += 1;
                }
            }
            if saturation_count > 0 {
                return Err(format!(
                    "NUMSBI_SUPPORT_SATURATION: {saturation_count}/{n_q} in-support query point(s) saturated the parameter support chart boundary"
                ));
            }

            let mut lps = Vec::with_capacity(n_q);
            for i in 0..n_q {
                let th = &flat_thetas[i * d..(i + 1) * d];
                let lp = posterior
                    .log_prob_theta_checked_f64(th, &y_vec)
                    .map_err(|e| format!("GraphIr log_prob failed at query {i}: {e}"))?;
                lps.push(lp);
            }

            if args.json {
                let lp_json: Vec<Value> = lps.iter().map(|&v| json_ext_f64(v)).collect();
                let doc = json!({
                    "ok": true,
                    "payload_kind": "GraphIr",
                    "capability": "NormalizedPosterior",
                    "n_queries": n_q,
                    "saturation_count": saturation_count,
                    "out_of_support_count": out_of_support_count,
                    "log_probs": lp_json,
                    "in_conformal_hpd": Value::Null,
                    "ood_score": Value::Null,
                    "is_ood": Value::Null,
                });
                serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
            } else {
                let mut out = String::new();
                let _ = writeln!(
                    out,
                    "Evaluated log-prob for {n_q} query point(s) (payload=GraphIr, saturation_count=0, out_of_support={out_of_support_count})"
                );
                for (i, &lp) in lps.iter().enumerate() {
                    let _ = writeln!(out, "  [{i}] log_q={lp:.6}");
                }
                Ok(out)
            }
        }
        LoadedPosterior::GraphIrStructured { posterior, .. } => {
            let schema = posterior.observation_schema();
            let ParsedObs::Ragged { flat, n_items } = parse_obs_for_schema(&obs_val, &schema)?
            else {
                unreachable!("structured schema always yields ParsedObs::Ragged");
            };
            let obs_rows = ragged_flat_to_rows(&flat, n_items, posterior.obs_dim);
            let d = posterior.param_dim;
            let (flat_thetas, n_q) = parse_theta_queries(&theta_val, d)?;
            let out_of_support_count = posterior
                .check_no_support_saturation(&flat_thetas, n_q)
                .map_err(|e| e.to_string())?;

            let ctx = posterior
                .encode_structured_f64(&obs_rows)
                .map_err(|e| format!("GraphIr structured encode failed: {e}"))?;

            let mut lps = Vec::with_capacity(n_q);
            for i in 0..n_q {
                let th = &flat_thetas[i * d..(i + 1) * d];
                let lp = posterior
                    .log_prob_with_ctx_checked_f64(th, &ctx)
                    .map_err(|e| format!("GraphIr structured log_prob failed at query {i}: {e}"))?;
                lps.push(lp);
            }

            if args.json {
                let lp_json: Vec<Value> = lps.iter().map(|&v| json_ext_f64(v)).collect();
                let doc = json!({
                    "ok": true,
                    "payload_kind": "GraphIr",
                    "capability": "NormalizedPosterior",
                    "n_queries": n_q,
                    "saturation_count": 0,
                    "out_of_support_count": out_of_support_count,
                    "log_probs": lp_json,
                    "in_conformal_hpd": Value::Null,
                    "ood_score": Value::Null,
                    "is_ood": Value::Null,
                });
                serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
            } else {
                let mut out = String::new();
                let _ = writeln!(
                    out,
                    "Evaluated log-prob for {n_q} query point(s) (payload=GraphIr, encoder={}, saturation_count=0, out_of_support={out_of_support_count})",
                    posterior.encoder_kind_label()
                );
                for (i, &lp) in lps.iter().enumerate() {
                    let _ = writeln!(out, "  [{i}] log_q={lp:.6}");
                }
                Ok(out)
            }
        }
    }
}

fn cmd_compare(args: &SbiCompareArgs) -> Result<String, String> {
    let doc = read_json_file(&args.data, "model comparison dataset")?;
    let models_arr = doc
        .get("models")
        .and_then(Value::as_array)
        .ok_or_else(|| "comparison dataset JSON missing required array `models`".to_owned())?;
    if models_arr.len() < 2 {
        return Err("`sbi compare` requires at least 2 candidate models".to_owned());
    }

    let mut model_names = Vec::with_capacity(models_arr.len());
    for (k, m) in models_arr.iter().enumerate() {
        // Fail closed on any present capability declaration that is not "NormalizedPosterior"
        if let Some(cap_val) = m.get("capability") {
            let Some(cap) = cap_val.as_str() else {
                return Err(format!(
                    "NUMSBI_CAPABILITY_VIOLATION: candidate model {k} has non-string capability ({cap_val}); model comparison requires \"NormalizedPosterior\""
                ));
            };
            if !cap.eq_ignore_ascii_case("NormalizedPosterior") {
                return Err(format!(
                    "NUMSBI_CAPABILITY_VIOLATION: candidate model {k} declares capability `{cap}`; model comparison requires NormalizedPosterior"
                ));
            }
        }
        let name = m
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("model_{k}"), ToOwned::to_owned);
        model_names.push(name);
    }

    let schema_flag = if let Some(flag) = args.schema {
        flag
    } else if let Some(raw) = doc.get("schema").and_then(Value::as_str) {
        parse_schema_str(raw)?
    } else if let Some(y0) = models_arr[0]
        .get("y")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        && let Some(first_elem) = y0.as_array().and_then(|a| a.first())
        && first_elem.is_array()
    {
        SbiSchemaFlag::ExchangeableSet
    } else {
        SbiSchemaFlag::Dense
    };

    let mut cfg = ModelComparisonConfig {
        alpha_ood: args.alpha_ood,
        seed: args.seed,
        ..ModelComparisonConfig::default()
    };
    if let Some(ep) = args.epochs {
        cfg.max_epochs = ep;
    }
    if let Some(hd) = args.hidden {
        cfg.hidden_dim = hd;
    }

    let obs_val = read_json_file(&args.obs, "observation")?;
    let pred = match schema_flag {
        SbiSchemaFlag::Dense => {
            let mut all_ys = Vec::new();
            let mut labels = Vec::new();
            let mut d_y: Option<usize> = None;
            for (k, m) in models_arr.iter().enumerate() {
                let y_v = m
                    .get("y")
                    .ok_or_else(|| format!("candidate model {k} missing required field `y`"))?;
                let (flat, n_k, cols) = parse_matrix_2d(y_v, &format!("models[{k}].y"))?;
                match d_y {
                    Some(d) if d != cols => {
                        return Err(format!("models[{k}].y has width {cols}, expected {d}"));
                    }
                    None => d_y = Some(cols),
                    _ => {}
                }
                all_ys.extend_from_slice(&flat);
                labels.extend(std::iter::repeat_n(k, n_k));
            }
            let dim = d_y.ok_or_else(|| "empty comparison dataset".to_owned())?;
            let mc = PrismModelComparison::fit_dense(&all_ys, dim, &labels, models_arr.len(), &cfg)
                .map_err(|e| format!("PrismModelComparison dense fit failed: {e}"))?;
            let obs = parse_obs_for_schema(&obs_val, &ObservationSchema::DenseVector { dim })?;
            let ParsedObs::Dense(y_obs) = obs else {
                unreachable!()
            };
            mc.evaluate_dense(&y_obs)
                .map_err(|e| format!("PrismModelComparison dense evaluate failed: {e}"))?
        }
        SbiSchemaFlag::ExchangeableSet | SbiSchemaFlag::NestedSet | SbiSchemaFlag::Sequence1D => {
            let mut all_flat = Vec::new();
            let mut all_offsets = vec![0_usize];
            let mut labels = Vec::new();
            let mut item_dim: Option<usize> = None;
            for (k, m) in models_arr.iter().enumerate() {
                let y_v = m
                    .get("y")
                    .ok_or_else(|| format!("candidate model {k} missing required field `y`"))?;
                let (flat, offs, n_k, width) = parse_ragged_3d(y_v, &format!("models[{k}].y"))?;
                match item_dim {
                    Some(d) if d != width => {
                        return Err(format!(
                            "models[{k}].y has item width {width}, expected {d}"
                        ));
                    }
                    None => item_dim = Some(width),
                    _ => {}
                }
                let base = all_offsets.last().copied().unwrap_or(0);
                all_flat.extend_from_slice(&flat);
                for &o in offs.iter().skip(1) {
                    let next = base
                        .checked_add(o)
                        .ok_or_else(|| "ragged comparison offset overflow".to_owned())?;
                    all_offsets.push(next);
                }
                labels.extend(std::iter::repeat_n(k, n_k));
            }
            let d_item = item_dim.ok_or_else(|| "empty comparison dataset".to_owned())?;
            let obs_schema = match schema_flag {
                SbiSchemaFlag::ExchangeableSet => {
                    ObservationSchema::ExchangeableSet { item_dim: d_item }
                }
                SbiSchemaFlag::NestedSet => ObservationSchema::NestedSet { item_dim: d_item },
                SbiSchemaFlag::Sequence1D => ObservationSchema::Sequence1D { channels: d_item },
                SbiSchemaFlag::Dense => unreachable!(),
            };
            let mc = PrismModelComparison::fit_ragged(
                obs_schema,
                &all_flat,
                &all_offsets,
                &labels,
                models_arr.len(),
                &cfg,
            )
            .map_err(|e| format!("PrismModelComparison ragged fit failed: {e}"))?;
            let obs = parse_obs_for_schema(&obs_val, &obs_schema)?;
            let ParsedObs::Ragged { flat, n_items } = obs else {
                unreachable!()
            };
            mc.evaluate_ragged(&flat, n_items)
                .map_err(|e| format!("PrismModelComparison ragged evaluate failed: {e}"))?
        }
    };

    let (verdict_str, best_model_idx, best_model_name, ood_abstained) = match pred.verdict {
        ModelComparisonVerdict::Accepted { best_model } => (
            "Accepted",
            Some(best_model),
            model_names.get(best_model).cloned(),
            false,
        ),
        ModelComparisonVerdict::OodAbstain => ("OodAbstain", None, None, true),
    };
    let bf_suppressed = ood_abstained || pred.log_bayes_factors.is_none();

    if args.json {
        let doc_out = json!({
            "ok": true,
            "verdict": verdict_str,
            "best_model_index": best_model_idx,
            "best_model": best_model_name,
            "ood_abstained": ood_abstained,
            "bf_suppressed": bf_suppressed,
            "model_names": model_names,
            "probs": pred.probs,
            "log_probs": pred.log_probs,
            "log_bayes_factors": if bf_suppressed { Value::Null } else { json!(pred.log_bayes_factors) },
            "conformal_p_values": pred.conformal_p_values,
            "union_p_value": pred.union_p_value,
            "ood_score": pred.ood_score,
        });
        serde_json::to_string_pretty(&doc_out).map_err(|e| e.to_string())
    } else {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Model comparison verdict: {verdict_str} (ood_abstained={ood_abstained}, bf_suppressed={bf_suppressed}, union_p={:.4}, ood_score={:.4})",
            pred.union_p_value, pred.ood_score
        );
        for (k, name) in model_names.iter().enumerate() {
            let _ = writeln!(
                out,
                "  [{k}] {name}: prob={:.4} | log_prob={:.4} | conformal_p={:.4}",
                pred.probs[k], pred.log_probs[k], pred.conformal_p_values[k]
            );
        }
        Ok(out)
    }
}

fn cmd_diagnose(args: &SbiDiagnoseArgs) -> Result<String, String> {
    let artifact = load_artifact_raw(&args.artifact)?;
    let loaded = load_verified_posterior(&artifact)?;
    let p = &artifact.provenance;

    match loaded {
        LoadedPosterior::Prism(prism) => {
            let s = prism.summary();
            let cal = &s.calibration;

            let obs_ood = if let Some(obs_path) = &args.obs {
                let obs_val = read_json_file(obs_path, "observation")?;
                let obs = parse_obs_for_schema(&obs_val, prism.schema())?;
                let cond = condition_prism(prism, &obs)?;
                Some((cond.ood_score(), cond.is_ood()))
            } else {
                None
            };

            if args.json {
                let doc = json!({
                    "ok": true,
                    "payload_kind": "Prism",
                    "schema": p.schema,
                    "artifact_id": p.artifact_id,
                    "model_id": p.model_id,
                    "capability": p.capability,
                    "backend": p.backend,
                    "arch": p.arch,
                    "precision": p.precision,
                    "param_dim": s.d_theta,
                    "summary_dim": s.summary_dim,
                    "n_total": s.n_total,
                    "n_train": s.n_train,
                    "n_selection": s.n_selection,
                    "n_calibration": s.n_calibration,
                    "active_members": s.active_members,
                    "member_weights": s.member_weights,
                    "stacked_selection_nll": json_ext_f64(s.stacked_selection_nll),
                    "calibration": {
                        "conformal_alpha": json_ext_f64(cal.conformal_alpha),
                        "conformal_hpd_threshold": json_ext_f64(cal.conformal_hpd_threshold),
                        "cal_mean_log_prob": json_ext_f64(cal.cal_mean_log_prob),
                        "cal_energy_score": json_ext_f64(cal.cal_energy_score),
                        "ood_median_dist": json_ext_f64(cal.ood_median_dist),
                        "ood_q95_threshold": json_ext_f64(cal.ood_q95_threshold),
                    },
                    "observation": obs_ood.map(|(score, flag)| json!({
                        "ood_score": json_ext_f64(score),
                        "is_ood": flag,
                    })),
                });
                serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
            } else {
                let mut out = String::new();
                let _ = writeln!(
                    out,
                    "Prism SBI Diagnostics: {} (model={}, capability={:?}, backend={:?})",
                    p.artifact_id, p.model_id, p.capability, p.backend
                );
                let _ = writeln!(
                    out,
                    "  dim={} | summary_dim={} | splits(train/sel/cal)={}/{}/{}",
                    s.d_theta, s.summary_dim, s.n_train, s.n_selection, s.n_calibration
                );
                let _ = writeln!(
                    out,
                    "  cal_mean_log_prob={:.4} | cal_energy_score={:.4} | conformal_hpd_threshold={:.4} (alpha={:.3})",
                    cal.cal_mean_log_prob,
                    cal.cal_energy_score,
                    cal.conformal_hpd_threshold,
                    cal.conformal_alpha
                );
                let _ = writeln!(
                    out,
                    "  ood_median_dist={:.4} | ood_q95_threshold={:.4}",
                    cal.ood_median_dist, cal.ood_q95_threshold
                );
                for (name, w) in s.active_members.iter().zip(s.member_weights.iter()) {
                    let _ = writeln!(out, "  member {name}: weight={w:.4}");
                }
                if let Some((score, flag)) = obs_ood {
                    let _ = writeln!(out, "  observation: ood_score={score:.4} | is_ood={flag}");
                }
                Ok(out)
            }
        }
        LoadedPosterior::GraphIrDense { ir, posterior } => {
            let obs_info = if let Some(obs_path) = &args.obs {
                let obs_val = read_json_file(obs_path, "observation")?;
                let schema = ObservationSchema::DenseVector {
                    dim: posterior.obs_dim,
                };
                let ParsedObs::Dense(y_vec) = parse_obs_for_schema(&obs_val, &schema)? else {
                    unreachable!("dense schema always yields ParsedObs::Dense");
                };
                let x = posterior.scaler.transform_row(&y_vec);
                let log_det = posterior
                    .stage0
                    .log_det_whiten_for_obs(&x)
                    .map_err(|e| format!("GraphIr stage0 conditioning failed: {e}"))?;
                Some(log_det)
            } else {
                None
            };

            if args.json {
                let doc = json!({
                    "ok": true,
                    "payload_kind": "GraphIr",
                    "schema": p.schema,
                    "artifact_id": p.artifact_id,
                    "model_id": p.model_id,
                    "capability": p.capability,
                    "backend": p.backend,
                    "arch": p.arch,
                    "precision": p.precision,
                    "topology": ir.topology,
                    "param_dim": posterior.param_dim,
                    "obs_dim": posterior.obs_dim,
                    "flow_kind": posterior.flow_kind_label(),
                    "n_members": posterior.n_members(),
                    "stack_weights": posterior.stack_weights(),
                    "scaler_used_isotropic": posterior.scaler.used_isotropic,
                    "scaler_max_to_median_std_ratio": json_ext_f64(posterior.scaler.max_to_median_std_ratio),
                    "n_tensors": ir.tensors.len(),
                    "parity_evidence": p.parity_evidence,
                    "grad_receipt": p.grad_receipt,
                    "observation": obs_info.map(|ld| json!({
                        "stage0_log_det_whiten": json_ext_f64(ld),
                        "ood_score": Value::Null,
                        "is_ood": Value::Null,
                    })),
                });
                serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
            } else {
                let mut out = String::new();
                let _ = writeln!(
                    out,
                    "GraphIr SBI Diagnostics: {} (model={}, capability={:?}, backend={:?}, topology={:?})",
                    p.artifact_id, p.model_id, p.capability, p.backend, ir.topology
                );
                let _ = writeln!(
                    out,
                    "  param_dim={} | obs_dim={} | flow_kind={} | n_members={} | n_tensors={}",
                    posterior.param_dim,
                    posterior.obs_dim,
                    posterior.flow_kind_label(),
                    posterior.n_members(),
                    ir.tensors.len()
                );
                if let Some(ld) = obs_info {
                    let _ = writeln!(out, "  observation: stage0_log_det_whiten={ld:.4}");
                }
                Ok(out)
            }
        }
        LoadedPosterior::GraphIrStructured { ir, posterior } => {
            let obs_schema = posterior.observation_schema();
            let obs_info = if let Some(obs_path) = &args.obs {
                let obs_val = read_json_file(obs_path, "observation")?;
                let ParsedObs::Ragged { flat, n_items } =
                    parse_obs_for_schema(&obs_val, &obs_schema)?
                else {
                    unreachable!("structured schema always yields ParsedObs::Ragged");
                };
                let rows = ragged_flat_to_rows(&flat, n_items, posterior.obs_dim);
                let _ = posterior
                    .encode_structured_f64(&rows)
                    .map_err(|e| format!("GraphIr structured encoding failed: {e}"))?;
                Some((n_items, posterior.stage0.log_det_whiten))
            } else {
                None
            };

            if args.json {
                let doc = json!({
                    "ok": true,
                    "payload_kind": "GraphIr",
                    "schema": p.schema,
                    "artifact_id": p.artifact_id,
                    "model_id": p.model_id,
                    "capability": p.capability,
                    "backend": p.backend,
                    "arch": p.arch,
                    "precision": p.precision,
                    "topology": ir.topology,
                    "observation_schema": format!("{obs_schema:?}"),
                    "encoder_kind": posterior.encoder_kind_label(),
                    "embed_dim": posterior.encoder.embed_dim(),
                    "param_dim": posterior.param_dim,
                    "obs_dim": posterior.obs_dim,
                    "flow_kind": posterior.flow_kind_label(),
                    "n_members": posterior.n_members(),
                    "stack_weights": posterior.stack_weights(),
                    "scaler_used_isotropic": posterior.scaler.used_isotropic,
                    "scaler_max_to_median_std_ratio": json_ext_f64(posterior.scaler.max_to_median_std_ratio),
                    "n_tensors": ir.tensors.len(),
                    "parity_evidence": p.parity_evidence,
                    "grad_receipt": p.grad_receipt,
                    "observation": obs_info.map(|(n_items, ld)| json!({
                        "n_items": n_items,
                        "stage0_log_det_whiten": json_ext_f64(ld),
                        "ood_score": Value::Null,
                        "is_ood": Value::Null,
                    })),
                });
                serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
            } else {
                let mut out = String::new();
                let _ = writeln!(
                    out,
                    "GraphIr Structured SBI Diagnostics: {} (model={}, capability={:?}, backend={:?}, topology={:?})",
                    p.artifact_id, p.model_id, p.capability, p.backend, ir.topology
                );
                let _ = writeln!(
                    out,
                    "  param_dim={} | obs_dim={} | encoder={} (embed_dim={}) | flow_kind={} | n_members={} | n_tensors={}",
                    posterior.param_dim,
                    posterior.obs_dim,
                    posterior.encoder_kind_label(),
                    posterior.encoder.embed_dim(),
                    posterior.flow_kind_label(),
                    posterior.n_members(),
                    ir.tensors.len()
                );
                if let Some((n_items, ld)) = obs_info {
                    let _ = writeln!(
                        out,
                        "  observation: n_items={n_items} | stage0_log_det_whiten={ld:.4}"
                    );
                }
                Ok(out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run_cli;

    fn tmp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "numenomics_sbi_cli_{tag}_{}_{}",
            std::process::id(),
            Substream::new(2027, PhaseDomain::Pilot, 0x5342_4954, 0).next_u64()
        ));
        fs::create_dir_all(&dir).expect("create tmp dir");
        dir
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_owned()).collect()
    }

    #[test]
    fn sbi_cli_end_to_end_fit_verify_sample_logprob_diagnose_and_fail_closed() {
        let dir = tmp_dir("e2e");
        let train_path = dir.join("train.json");
        let art_path = dir.join("model.numsbi.json");
        let obs_path = dir.join("obs.json");
        let theta_path = dir.join("theta.json");
        let draws_csv = dir.join("draws.csv");
        let ps_path = dir.join("prior_shift.json");

        // Generate synthetic 1D bounded linear-Gaussian dataset (N=80)
        let mut rng = Substream::new(1234, PhaseDomain::Pilot, 1, 0);
        let mut thetas = Vec::new();
        let mut ys = Vec::new();
        for _ in 0..80 {
            let th = 0.1 + 0.8 * rng.uniform_f64();
            let y = th + 0.12 * rng.normal_f64();
            thetas.push(vec![th]);
            ys.push(vec![y]);
        }
        fs::write(
            &train_path,
            serde_json::to_string(&json!({
                "theta": thetas,
                "y": ys,
                "supports": [{"bounded": [0.0, 1.0]}],
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            &obs_path,
            serde_json::to_string(&json!({"y": [0.55]})).unwrap(),
        )
        .unwrap();
        fs::write(
            &theta_path,
            serde_json::to_string(&json!({"theta": [[0.55], [0.25], [-0.5]]})).unwrap(),
        )
        .unwrap();

        // 1. Fit verified `.numsbi/v1` artifact
        let fit_out = run_cli(&s(&[
            "sbi",
            "fit",
            "--data",
            train_path.to_str().unwrap(),
            "--out",
            art_path.to_str().unwrap(),
            "--epochs",
            "6",
            "--hidden",
            "12",
            "--seed",
            "7",
            "--json",
        ]))
        .expect("sbi fit must succeed");
        let fit_v: Value = serde_json::from_str(&fit_out).unwrap();
        assert_eq!(fit_v["ok"], json!(true));
        assert_eq!(fit_v["schema"], json!("numsbi/v1"));
        assert_eq!(fit_v["capability"], json!("NormalizedPosterior"));

        // 2. Verify accepted artifact
        let ver_out = run_cli(&s(&["sbi", "verify", art_path.to_str().unwrap(), "--json"]))
            .expect("sbi verify must accept valid artifact");
        let ver_v: Value = serde_json::from_str(&ver_out).unwrap();
        assert_eq!(ver_v["status"], json!("ACCEPTED"));
        assert_eq!(ver_v["payload_kind"], json!("Prism"));
        assert_eq!(ver_v["backend"], json!("CpuF64"));

        // 3. Sample + write atomic CSV
        let samp_out = run_cli(&s(&[
            "sbi",
            "sample",
            art_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--draws",
            "64",
            "--seed",
            "9",
            "--out",
            draws_csv.to_str().unwrap(),
            "--json",
        ]))
        .expect("sbi sample must succeed");
        let samp_v: Value = serde_json::from_str(&samp_out).unwrap();
        assert_eq!(samp_v["n_draws"], json!(64));
        assert!(draws_csv.exists());

        // 4. Prior-shift resampling emits weighted_is_with_diagnostics + escalate_or_retrain
        let cands: Vec<Vec<f64>> = (0..32)
            .map(|i| vec![0.1 + 0.8 * f64::from(i) / 31.0])
            .collect();
        let lrs: Vec<f64> = cands.iter().map(|c| -2.0 * (c[0] - 0.7).powi(2)).collect();
        fs::write(
            &ps_path,
            serde_json::to_string(&json!({"candidates": cands, "log_ratios": lrs})).unwrap(),
        )
        .unwrap();
        let ps_out = run_cli(&s(&[
            "sbi",
            "sample",
            art_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--draws",
            "32",
            "--prior-shift",
            ps_path.to_str().unwrap(),
            "--json",
        ]))
        .expect("sbi sample --prior-shift must succeed");
        let ps_v: Value = serde_json::from_str(&ps_out).unwrap();
        assert_eq!(ps_v["method_tier"], json!("weighted_is_with_diagnostics"));
        assert!(ps_v["ess"].as_f64().unwrap() > 1.0);
        assert!(ps_v["escalate_or_retrain"].is_boolean());

        // 5. Log-prob evaluates interior points and returns null for strictly out-of-support
        let lp_out = run_cli(&s(&[
            "sbi",
            "log-prob",
            art_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--theta",
            theta_path.to_str().unwrap(),
            "--json",
        ]))
        .expect("sbi log-prob must succeed");
        let lp_v: Value = serde_json::from_str(&lp_out).unwrap();
        assert_eq!(lp_v["saturation_count"], json!(0));
        assert_eq!(lp_v["out_of_support_count"], json!(1));
        assert!(lp_v["log_probs"][0].is_f64());
        assert_eq!(lp_v["log_probs"][2], json!("-inf"));
        assert_eq!(lp_v["in_conformal_hpd"][2], json!(false));

        // 5b. Out-of-support query still yields in_conformal_hpd == false even when threshold is +inf,
        // and diagnose --json preserves extended non-finite calibration floats via "inf"/"-inf" tags
        let mut inf_art: Value =
            serde_json::from_str(&fs::read_to_string(&art_path).unwrap()).unwrap();
        inf_art["payload"]["Prism"]["summary"]["calibration"]["conformal_hpd_threshold"] =
            json!("inf");
        inf_art["payload"]["Prism"]["summary"]["calibration"]["cal_mean_log_prob"] = json!("-inf");
        let inf_art_path = dir.join("inf_cal.numsbi.json");
        fs::write(&inf_art_path, serde_json::to_string(&inf_art).unwrap()).unwrap();
        let lp_inf_out = run_cli(&s(&[
            "sbi",
            "log-prob",
            inf_art_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--theta",
            theta_path.to_str().unwrap(),
            "--json",
        ]))
        .expect("log-prob with +inf threshold must succeed");
        let lp_inf_v: Value = serde_json::from_str(&lp_inf_out).unwrap();
        assert_eq!(lp_inf_v["in_conformal_hpd"][2], json!(false));

        let diag_inf_out = run_cli(&s(&[
            "sbi",
            "diagnose",
            inf_art_path.to_str().unwrap(),
            "--json",
        ]))
        .expect("diagnose with extended floats must succeed");
        let diag_inf_v: Value = serde_json::from_str(&diag_inf_out).unwrap();
        assert_eq!(
            diag_inf_v["calibration"]["conformal_hpd_threshold"],
            json!("inf")
        );
        assert_eq!(
            diag_inf_v["calibration"]["cal_mean_log_prob"],
            json!("-inf")
        );

        // 5c. Malformed JSON in `sbi verify --json` emits structured REJECTED receipt
        let malformed_path = dir.join("malformed.numsbi.json");
        fs::write(&malformed_path, "{ not valid json").unwrap();
        let mal_err = run_cli(&s(&[
            "sbi",
            "verify",
            malformed_path.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("malformed JSON must be rejected");
        let mal_v: Value = serde_json::from_str(&mal_err).unwrap();
        assert_eq!(mal_v["status"], json!("REJECTED"));
        assert_eq!(mal_v["errors"][0]["code"], json!("NUMSBI_INVALID_JSON"));

        // 6. Log-prob fails closed on support-boundary saturation (1e-20 inside (0,1) clamps logit)
        let sat_path = dir.join("theta_sat.json");
        fs::write(
            &sat_path,
            serde_json::to_string(&json!({"theta": [[1e-20]]})).unwrap(),
        )
        .unwrap();
        let sat_err = run_cli(&s(&[
            "sbi",
            "log-prob",
            art_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--theta",
            sat_path.to_str().unwrap(),
        ]))
        .expect_err("saturated boundary query must fail closed");
        assert!(
            sat_err.contains("NUMSBI_SUPPORT_SATURATION"),
            "got: {sat_err}"
        );

        // 7. Diagnose reports calibration + observation OOD
        let diag_out = run_cli(&s(&[
            "sbi",
            "diagnose",
            art_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--json",
        ]))
        .expect("sbi diagnose must succeed");
        let diag_v: Value = serde_json::from_str(&diag_out).unwrap();
        assert_eq!(diag_v["ok"], json!(true));
        assert!(diag_v["observation"]["ood_score"].is_f64());

        // 8. Mutated SilentTf32 artifact fails `sbi verify` with structured REJECTED JSON receipt
        let mut raw_art: Value =
            serde_json::from_str(&fs::read_to_string(&art_path).unwrap()).unwrap();
        raw_art["provenance"]["precision"] = json!("SilentTf32");
        let bad_path = dir.join("bad_tf32.numsbi.json");
        fs::write(&bad_path, serde_json::to_string(&raw_art).unwrap()).unwrap();
        let bad_err = run_cli(&s(&["sbi", "verify", bad_path.to_str().unwrap(), "--json"]))
            .expect_err("SilentTf32 artifact must be rejected");
        let bad_v: Value = serde_json::from_str(&bad_err).unwrap();
        assert_eq!(bad_v["status"], json!("REJECTED"));
        assert_eq!(
            bad_v["errors"][0]["code"],
            json!("NUMSBI_DISALLOWED_GPU_CONFIG")
        );

        // 9. PosteriorSampler artifact fails closed on `log-prob` and `sample --prior-shift`
        let mut ps_art: Value =
            serde_json::from_str(&fs::read_to_string(&art_path).unwrap()).unwrap();
        ps_art["provenance"]["capability"] = json!("PosteriorSampler");
        let sampler_path = dir.join("sampler_only.numsbi.json");
        fs::write(&sampler_path, serde_json::to_string(&ps_art).unwrap()).unwrap();
        let cap_err = run_cli(&s(&[
            "sbi",
            "log-prob",
            sampler_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--theta",
            theta_path.to_str().unwrap(),
        ]))
        .expect_err("PosteriorSampler must fail closed on log-prob");
        assert!(
            cap_err.contains("NUMSBI_CAPABILITY_VIOLATION"),
            "got: {cap_err}"
        );
        let ps_cap_err = run_cli(&s(&[
            "sbi",
            "sample",
            sampler_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--prior-shift",
            ps_path.to_str().unwrap(),
        ]))
        .expect_err("PosteriorSampler must fail closed on --prior-shift");
        assert!(
            ps_cap_err.contains("NUMSBI_CAPABILITY_VIOLATION"),
            "got: {ps_cap_err}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sbi_cli_compare_accepts_in_distribution_and_abstains_with_suppressed_bf_on_ood() {
        let dir = tmp_dir("compare");
        let data_path = dir.join("models.json");
        let obs_id_path = dir.join("obs_id.json");
        let obs_ood_path = dir.join("obs_ood.json");

        let mut rng = Substream::new(2028, PhaseDomain::Pilot, 2, 0);
        let mut y0 = Vec::new();
        let mut y1 = Vec::new();
        for _ in 0..160 {
            y0.push(vec![-2.0 + 0.3 * rng.normal_f64(), 0.3 * rng.normal_f64()]);
            y1.push(vec![2.0 + 0.3 * rng.normal_f64(), 0.3 * rng.normal_f64()]);
        }
        fs::write(
            &data_path,
            serde_json::to_string(&json!({
                "models": [
                    {"name": "left_cluster", "y": y0},
                    {"name": "right_cluster", "y": y1},
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            &obs_id_path,
            serde_json::to_string(&json!({"y": [2.05, -0.05]})).unwrap(),
        )
        .unwrap();
        fs::write(
            &obs_ood_path,
            serde_json::to_string(&json!({"y": [50.0, -50.0]})).unwrap(),
        )
        .unwrap();

        let id_out = run_cli(&s(&[
            "sbi",
            "compare",
            "--data",
            data_path.to_str().unwrap(),
            "--obs",
            obs_id_path.to_str().unwrap(),
            "--epochs",
            "12",
            "--hidden",
            "16",
            "--json",
        ]))
        .expect("in-distribution compare must succeed");
        let id_v: Value = serde_json::from_str(&id_out).unwrap();
        assert_eq!(id_v["verdict"], json!("Accepted"));
        assert_eq!(id_v["best_model"], json!("right_cluster"));
        assert_eq!(id_v["bf_suppressed"], json!(false));
        assert!(id_v["log_bayes_factors"].is_array());

        let ood_out = run_cli(&s(&[
            "sbi",
            "compare",
            "--data",
            data_path.to_str().unwrap(),
            "--obs",
            obs_ood_path.to_str().unwrap(),
            "--epochs",
            "12",
            "--hidden",
            "16",
            "--json",
        ]))
        .expect("OOD compare must succeed with abstention");
        let ood_v: Value = serde_json::from_str(&ood_out).unwrap();
        assert_eq!(ood_v["verdict"], json!("OodAbstain"));
        assert_eq!(ood_v["ood_abstained"], json!(true));
        assert_eq!(ood_v["bf_suppressed"], json!(true));
        assert!(ood_v["log_bayes_factors"].is_null());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sbi_cli_validates_support_objects_and_malformed_compare_capabilities() {
        // 1. {lower, upper} combines into Bounded; ambiguous or unknown keys fail closed
        let sups = parse_supports(
            &json!([
                "unbounded",
                {"lower": -1.0, "upper": 2.5},
                {"lower": 0.0},
                {"upper": 5.0},
            ]),
            4,
        )
        .expect("valid supports including lower+upper must parse");
        assert_eq!(sups[1], ParamSupport::Bounded { lo: -1.0, hi: 2.5 });
        assert!(parse_supports(&json!([{"bounded": [0.0, 1.0], "lower": 0.0}]), 1).is_err());
        assert!(parse_supports(&json!([{"lower": 0.0, "extra": 1.0}]), 1).is_err());
        assert!(parse_supports(&json!([{}]), 1).is_err());

        // 2. Non-string / non-NormalizedPosterior capability declarations in `compare` fail closed
        let dir = tmp_dir("compare_cap");
        let obs_path = dir.join("obs.json");
        fs::write(&obs_path, r#"{"y":[0.0]}"#).unwrap();
        for bad_cap in [
            json!(null),
            json!(false),
            json!({}),
            json!("PosteriorSampler"),
        ] {
            let p = dir.join("bad_models.json");
            fs::write(
                &p,
                serde_json::to_string(&json!({
                    "models": [
                        {"name": "m0", "capability": bad_cap, "y": [[0.0], [1.0]]},
                        {"name": "m1", "y": [[2.0], [3.0]]},
                    ]
                }))
                .unwrap(),
            )
            .unwrap();
            let err = run_cli(&s(&[
                "sbi",
                "compare",
                "--data",
                p.to_str().unwrap(),
                "--obs",
                obs_path.to_str().unwrap(),
            ]))
            .expect_err("malformed capability must fail closed");
            assert!(
                err.contains("NUMSBI_CAPABILITY_VIOLATION"),
                "expected NUMSBI_CAPABILITY_VIOLATION, got: {err}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sbi_cli_verify_policy_and_escalate_end_to_end() {
        let dir = tmp_dir("policy_escalate");

        // 1. Escalate across all 4 routes -> write verified sbi-policy/v1 -> verify-policy ACCEPTED
        let cases = [
            (
                "accept",
                json!({
                    "ood_rejected": false,
                    "psis_k_hat": 0.42,
                    "has_explicit_likelihood": true,
                    "transport_frozen_before_sampling": true,
                    "target_is_heavy_tailed": true,
                    "base_is_heavy_tailed": true,
                    "bridge_cross_fitted": true,
                    "tsnpe_defensive_beta": 0.10
                }),
                "accept_amortized",
            ),
            (
                "psis",
                json!({
                    "ood_rejected": false,
                    "psis_k_hat": 0.62,
                    "has_explicit_likelihood": true,
                    "transport_frozen_before_sampling": true,
                    "target_is_heavy_tailed": false,
                    "base_is_heavy_tailed": false,
                    "bridge_cross_fitted": true
                }),
                "psis_reweight",
            ),
            (
                "mcmc",
                json!({
                    "ood_rejected": false,
                    "psis_k_hat": 0.85,
                    "has_explicit_likelihood": true,
                    "transport_frozen_before_sampling": true,
                    "target_is_heavy_tailed": true,
                    "base_is_heavy_tailed": true,
                    "bridge_cross_fitted": true
                }),
                "escalate_mcmc_smc",
            ),
            (
                "tsnpe",
                json!({
                    "ood_rejected": true,
                    "has_explicit_likelihood": false,
                    "transport_frozen_before_sampling": true,
                    "target_is_heavy_tailed": false,
                    "base_is_heavy_tailed": false,
                    "bridge_cross_fitted": false,
                    "tsnpe_defensive_beta": 0.15
                }),
                "tsnpe_defensive_round",
            ),
        ];

        for (tag, payload, expected_route) in cases {
            let in_path = dir.join(format!("in_{tag}.json"));
            let pol_path = dir.join(format!("pol_{tag}.json"));
            fs::write(&in_path, serde_json::to_string_pretty(&payload).unwrap()).unwrap();
            let esc_out = run_cli(&s(&[
                "sbi",
                "escalate",
                "--input",
                in_path.to_str().unwrap(),
                "--out",
                pol_path.to_str().unwrap(),
                "--json",
            ]))
            .expect("valid escalation inputs must succeed");
            let esc_v: Value = serde_json::from_str(&esc_out).unwrap();
            assert_eq!(esc_v["schema"], json!("sbi-policy/v1"));
            assert_eq!(esc_v["kind"], json!("escalation"));
            assert_eq!(esc_v["route"], json!(expected_route));

            let ver_out = run_cli(&s(&[
                "sbi",
                "verify-policy",
                pol_path.to_str().unwrap(),
                "--json",
            ]))
            .expect("emitted policy must pass verify-policy");
            let ver_v: Value = serde_json::from_str(&ver_out).unwrap();
            assert_eq!(ver_v["status"], json!("ACCEPTED"));
            assert_eq!(ver_v["errors"], json!([]));
        }

        // 2. Lipschitz barrier violation in `escalate` fails closed
        let bad_in = dir.join("in_bad_lip.json");
        fs::write(
            &bad_in,
            serde_json::to_string(&json!({
                "ood_rejected": true,
                "psis_k_hat": 0.90,
                "has_explicit_likelihood": true,
                "transport_frozen_before_sampling": true,
                "target_is_heavy_tailed": true,
                "base_is_heavy_tailed": false,
                "bridge_cross_fitted": true
            }))
            .unwrap(),
        )
        .unwrap();
        let err_lip = run_cli(&s(&["sbi", "escalate", bad_in.to_str().unwrap()]))
            .expect_err("light base on heavy target must fail closed");
        assert!(err_lip.contains("ESCALATION_LIPSCHITZ_BARRIER_LIGHT_BASE"));

        // 3. `verify-policy --json` structured REJECTED receipts (non_fm violations, unknown fields, bad JSON, missing file)
        let bad_nonfm = dir.join("bad_nonfm.json");
        fs::write(
            &bad_nonfm,
            serde_json::to_string(&json!({
                "schema": "sbi-policy/v1",
                "kind": "non_fm",
                "method": "conditional_mean_flow",
                "claimed_capability": "normalized_posterior",
                "base_head_normalized": true,
                "psis_gate_enabled": false,
                "base_kl_nats_x100": 0,
                "max_hybrid_kl_nats_x100": 200,
                "target_is_multimodal_bayesian": true
            }))
            .unwrap(),
        )
        .unwrap();
        let rej_nonfm = run_cli(&s(&[
            "sbi",
            "verify-policy",
            bad_nonfm.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("CMF claiming normalized_posterior must reject");
        let rej_v: Value = serde_json::from_str(&rej_nonfm).unwrap();
        assert_eq!(rej_v["status"], json!("REJECTED"));
        assert_eq!(
            rej_v["errors"][0]["code"],
            json!("NONFM_CMF_MUST_BE_SAMPLER")
        );

        let bad_extra = dir.join("bad_extra.json");
        fs::write(
            &bad_extra,
            r#"{"schema":"sbi-policy/v1","kind":"non_fm","extra":1}"#,
        )
        .unwrap();
        let rej_extra = run_cli(&s(&[
            "sbi",
            "verify-policy",
            bad_extra.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("unknown field must reject");
        let rej_extra_v: Value = serde_json::from_str(&rej_extra).unwrap();
        assert_eq!(rej_extra_v["status"], json!("REJECTED"));
        assert_eq!(
            rej_extra_v["errors"][0]["code"],
            json!("POLICY_DESERIALIZE_ERROR")
        );

        let bad_json = dir.join("bad.json");
        fs::write(&bad_json, "{not-json").unwrap();
        let rej_json = run_cli(&s(&[
            "sbi",
            "verify-policy",
            bad_json.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("malformed JSON must reject");
        let rej_json_v: Value = serde_json::from_str(&rej_json).unwrap();
        assert_eq!(
            rej_json_v["errors"][0]["code"],
            json!("POLICY_INVALID_JSON")
        );

        let missing = dir.join("does_not_exist.json");
        let rej_io = run_cli(&s(&[
            "sbi",
            "verify-policy",
            missing.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("missing file must reject");
        let rej_io_v: Value = serde_json::from_str(&rej_io).unwrap();
        assert_eq!(rej_io_v["errors"][0]["code"], json!("POLICY_IO_ERROR"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sbi_cli_graph_ir_verify_sample_log_prob_prior_shift_diagnose_and_guards() {
        use numenomics_sbi::prism::{
            CpuCompactMlpMember, CpuDualCouplingBlockMember, CpuDualCouplingEnsembleSnapshot,
            CpuDualCouplingMemberSnapshot, CpuLinearSnapshot, CpuLowRankBaseMember,
            CpuMobiusMember, ExportedFlowCore, ExportedStage0, GraphTopologyKind,
            IsotropicRmsScaler, Stage0RidgeTransport, SupportBoundSpec,
        };

        let dir = std::env::temp_dir().join(format!(
            "numenomics_sbi_graph_ir_cli_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let zero_lin = |in_d: usize, out_d: usize| CpuLinearSnapshot {
            in_dim: in_d,
            out_dim: out_d,
            weight: vec![0.0; in_d * out_d],
            bias: vec![0.0; out_d],
        };
        let d = 2_usize;
        let obs_dim = 2_usize;
        let blk = CpuDualCouplingBlockMember {
            act_log_scale: vec![0.0; d],
            act_bias: vec![0.0; d],
            perm_fwd: vec![1, 0],
            perm_inv: vec![1, 0],
            d1: 1,
            d2: 1,
            net1: CpuCompactMlpMember {
                fc1: zero_lin(1 + obs_dim, 4),
                fc2: zero_lin(4, 4),
                out: zero_lin(4, 2),
            },
            net2: CpuCompactMlpMember {
                fc1: zero_lin(1 + obs_dim, 4),
                fc2: zero_lin(4, 4),
                out: zero_lin(4, 2),
            },
        };
        let mobius = CpuMobiusMember {
            mlp: CpuCompactMlpMember {
                fc1: zero_lin(obs_dim, 4),
                fc2: zero_lin(4, 4),
                out: zero_lin(4, d),
            },
            max_ball_norm: 0.85,
        };
        let low_rank_base = CpuLowRankBaseMember {
            fc1: zero_lin(obs_dim, 4),
            out_mu: zero_lin(4, d),
            out_log_d: zero_lin(4, d),
            out_u: zero_lin(4, d),
            dim: d,
            rank: 1,
        };
        let snap = CpuDualCouplingEnsembleSnapshot {
            dim: d,
            cond_dim: obs_dim,
            stack_weights: vec![0.6, 0.4],
            members: vec![
                CpuDualCouplingMemberSnapshot {
                    blocks: vec![blk.clone()],
                    mobius: Some(mobius.clone()),
                    low_rank_base: Some(low_rank_base.clone()),
                },
                CpuDualCouplingMemberSnapshot {
                    blocks: vec![blk],
                    mobius: Some(mobius),
                    low_rank_base: Some(low_rank_base),
                },
            ],
        };
        let visits = snap.coupling_visits();
        let req_depth = visits.len();
        let blobs = snap.to_named_tensor_blobs();

        let mut chol = vec![0.0; d * d];
        for i in 0..d {
            chol[i * d + i] = 1.0;
        }
        let posterior = ExportedDensePosterior {
            param_dim: d,
            obs_dim,
            bounds: vec![
                SupportBoundSpec::Bounded { lo: 0.0, hi: 1.0 },
                SupportBoundSpec::Unbounded,
            ],
            scaler: IsotropicRmsScaler {
                mean: vec![0.0, 0.0],
                scale: vec![1.0, 1.0],
                used_isotropic: true,
                max_to_median_std_ratio: 1.0,
            },
            stage0: ExportedStage0::Ridge(Stage0RidgeTransport {
                param_dim: d,
                obs_dim,
                mean_u: vec![0.0; d],
                mean_x: vec![0.0; obs_dim],
                weight: vec![0.0; obs_dim * d],
                chol_lower: chol,
                log_det_whiten: 0.0,
                selected_ridge: None,
            }),
            flow: ExportedFlowCore::DualCouplingEnsemble(snap),
        };
        let config_json = serde_json::to_string(&posterior).unwrap();

        let make_art = |cap: ArtifactCapability, cfg_j: String| NumsbiArtifactV1 {
            provenance: NumsbiProvenanceV1 {
                schema: NUMSBI_SCHEMA_V1.to_owned(),
                artifact_id: "gpu-graph-ir-test".to_owned(),
                model_id: "demo-2d-dual".to_owned(),
                simulator_version: "v1".to_owned(),
                backend: TrainBackendKind::BurnWgpuVulkan,
                arch: GpuArchTier::NvidiaSm120Blackwell,
                precision: TrainPrecisionMode::NativeF32,
                burn_ge_023: false,
                cuda_tf32_opt_out: false,
                shared_autotune_cache: false,
                capability: cap,
                support_charts_fitted_in_f64: true,
                calibration_computed_in_f64: true,
                parity_evidence: match cap {
                    ArtifactCapability::NormalizedPosterior => ParityEvidence::LogDensity {
                        n_probe: 64,
                        n_nonfinite: 0,
                        median_nats: 1e-4,
                        p90_nats: 2e-4,
                        max_nats: 4e-4,
                        cpu32_median_nats: 1e-4,
                        cpu32_p90_nats: 2e-4,
                    },
                    ArtifactCapability::PosteriorSampler => ParityEvidence::SampleMap {
                        n_probe: 64,
                        n_nonfinite: 0,
                        max_scaled_diff: 1e-3,
                    },
                },
                grad_receipt: GradParityReceipt {
                    driver_build_id: "burn-0.22.1-wgpu".to_owned(),
                    op_families_checked: true,
                    full_batch_checked: true,
                    n_nonfinite: 0,
                    max_rel_err: 1e-4,
                },
            },
            payload: ArtifactPayloadV1::GraphIr(TypedGraphIrArtifact {
                topology: GraphTopologyKind::GmmCouplingFlow,
                param_dim: d,
                causal_edges: Vec::new(),
                coupling_visits: visits.clone(),
                required_inversion_depth: req_depth,
                inversion_depth_executed: req_depth,
                config_json: cfg_j,
                tensors: blobs.clone(),
            }),
        };

        let art_path = dir.join("graph_ir.numsbi.json");
        fs::write(
            &art_path,
            serde_json::to_string_pretty(&make_art(
                ArtifactCapability::NormalizedPosterior,
                config_json.clone(),
            ))
            .unwrap(),
        )
        .unwrap();
        let obs_path = dir.join("obs.json");
        fs::write(&obs_path, r#"{"y": [0.2, -0.3]}"#).unwrap();
        let theta_path = dir.join("theta.json");
        fs::write(&theta_path, r#"{"theta": [[0.5, 0.1], [-0.2, 0.1]]}"#).unwrap();

        let s = |xs: &[&str]| -> Vec<String> { xs.iter().map(|v| (*v).to_owned()).collect() };

        // 1. Verify ACCEPTED
        let ver_out = run_cli(&s(&["sbi", "verify", art_path.to_str().unwrap(), "--json"]))
            .expect("GraphIr verify should pass");
        let ver_v: Value = serde_json::from_str(&ver_out).unwrap();
        assert_eq!(ver_v["status"], json!("ACCEPTED"));
        assert_eq!(ver_v["payload_kind"], json!("GraphIr"));

        // 2. Sample draws & log_qs
        let samp_out = run_cli(&s(&[
            "sbi",
            "sample",
            art_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--draws",
            "16",
            "--seed",
            "7",
            "--json",
        ]))
        .expect("GraphIr sample should succeed");
        let samp_v: Value = serde_json::from_str(&samp_out).unwrap();
        assert_eq!(samp_v["payload_kind"], json!("GraphIr"));
        assert_eq!(samp_v["n_draws"], json!(16));
        assert!(samp_v["log_qs"].is_array());
        assert_eq!(samp_v["log_qs"].as_array().unwrap().len(), 16);
        for row in samp_v["draws"].as_array().unwrap() {
            let x0 = row[0].as_f64().unwrap();
            assert!(x0 > 0.0 && x0 < 1.0);
        }

        // 3. Log-prob interior + out-of-support (-inf)
        let lp_out = run_cli(&s(&[
            "sbi",
            "log-prob",
            art_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--theta",
            theta_path.to_str().unwrap(),
            "--json",
        ]))
        .expect("GraphIr log-prob should succeed");
        let lp_v: Value = serde_json::from_str(&lp_out).unwrap();
        assert_eq!(lp_v["payload_kind"], json!("GraphIr"));
        assert_eq!(lp_v["out_of_support_count"], json!(1));
        assert!(lp_v["log_probs"][0].is_f64());
        assert_eq!(lp_v["log_probs"][1], json!("-inf"));
        assert!(lp_v["in_conformal_hpd"].is_null());

        // 4. Prior-shift resampling on GraphIr
        let ps_path = dir.join("prior_shift.json");
        fs::write(
            &ps_path,
            json!({
                "candidates": samp_v["draws"],
                "log_ratios": vec![0.0_f64; 16],
            })
            .to_string(),
        )
        .unwrap();
        let ps_out = run_cli(&s(&[
            "sbi",
            "sample",
            art_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--prior-shift",
            ps_path.to_str().unwrap(),
            "--draws",
            "8",
            "--seed",
            "9",
            "--json",
        ]))
        .expect("GraphIr prior-shift should succeed");
        let ps_v: Value = serde_json::from_str(&ps_out).unwrap();
        assert_eq!(ps_v["payload_kind"], json!("GraphIr"));
        assert_eq!(ps_v["n_draws"], json!(8));

        // 5. Diagnose GraphIr with --obs
        let diag_out = run_cli(&s(&[
            "sbi",
            "diagnose",
            art_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--json",
        ]))
        .expect("GraphIr diagnose should succeed");
        let diag_v: Value = serde_json::from_str(&diag_out).unwrap();
        assert_eq!(diag_v["payload_kind"], json!("GraphIr"));
        assert_eq!(diag_v["flow_kind"], json!("DualCouplingEnsemble"));
        assert_eq!(diag_v["n_members"], json!(2));
        assert!(diag_v["observation"]["stage0_log_det_whiten"].is_f64());

        // 6. PosteriorSampler GraphIr: sample works with log_qs=null; log-prob & prior-shift fail closed!
        let sampler_path = dir.join("graph_ir_sampler.numsbi.json");
        fs::write(
            &sampler_path,
            serde_json::to_string_pretty(&make_art(
                ArtifactCapability::PosteriorSampler,
                config_json,
            ))
            .unwrap(),
        )
        .unwrap();
        let s_out = run_cli(&s(&[
            "sbi",
            "sample",
            sampler_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--draws",
            "4",
            "--seed",
            "3",
            "--json",
        ]))
        .expect("PosteriorSampler GraphIr sample should succeed");
        let s_v: Value = serde_json::from_str(&s_out).unwrap();
        assert!(s_v["log_qs"].is_null());

        let lp_err = run_cli(&s(&[
            "sbi",
            "log-prob",
            sampler_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--theta",
            theta_path.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("PosteriorSampler GraphIr log-prob must fail closed");
        assert!(lp_err.contains("NUMSBI_CAPABILITY_VIOLATION"));

        let ps_err = run_cli(&s(&[
            "sbi",
            "sample",
            sampler_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--prior-shift",
            ps_path.to_str().unwrap(),
            "--draws",
            "4",
            "--json",
        ]))
        .expect_err("PosteriorSampler GraphIr prior-shift must fail closed");
        assert!(ps_err.contains("NUMSBI_CAPABILITY_VIOLATION"));

        // 7. P1 #5 regression: `sbi verify` must reject corrupted embedded GraphIr config_json
        // (e.g., invalid support bound span or malformed ExportedDensePosterior).
        let mut bad_post = posterior;
        bad_post.bounds[0] = SupportBoundSpec::Bounded {
            lo: -1e308,
            hi: 1e308,
        };
        let corrupt_art = make_art(
            ArtifactCapability::NormalizedPosterior,
            serde_json::to_string(&bad_post).unwrap(),
        );
        let corrupt_path = dir.join("corrupt_graph_ir.numsbi.json");
        fs::write(&corrupt_path, serde_json::to_string(&corrupt_art).unwrap()).unwrap();
        let corrupt_err = run_cli(&s(&[
            "sbi",
            "verify",
            corrupt_path.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("sbi verify must reject invalid embedded GraphIr posterior");
        let corrupt_v: Value = serde_json::from_str(&corrupt_err).unwrap();
        assert_eq!(corrupt_v["status"], json!("REJECTED"));
        assert_eq!(
            corrupt_v["errors"][0]["code"],
            json!("NUMSBI_INVALID_GRAPH_IR_CONFIG")
        );

        // Extra-key injection (`"encoder": null`) cannot bypass dense GraphIr verification
        let mut bypass_val: Value = serde_json::to_value(&bad_post).unwrap();
        bypass_val["encoder"] = Value::Null;
        let bypass_art = make_art(
            ArtifactCapability::NormalizedPosterior,
            bypass_val.to_string(),
        );
        let bypass_path = dir.join("bypass_graph_ir.numsbi.json");
        fs::write(&bypass_path, serde_json::to_string(&bypass_art).unwrap()).unwrap();
        let bypass_err = run_cli(&s(&[
            "sbi",
            "verify",
            bypass_path.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("injected encoder:null must not bypass dense GraphIr validation");
        assert!(bypass_err.contains("NUMSBI_INVALID_GRAPH_IR_CONFIG"));

        // Generic metadata-only GraphIr (`{}`) stays accepted for FFI/Python parity
        let generic_art = make_art(ArtifactCapability::NormalizedPosterior, "{}".to_owned());
        let generic_path = dir.join("generic_graph_ir.numsbi.json");
        fs::write(&generic_path, serde_json::to_string(&generic_art).unwrap()).unwrap();
        let gen_out = run_cli(&s(&[
            "sbi",
            "verify",
            generic_path.to_str().unwrap(),
            "--json",
        ]))
        .expect("generic metadata-only GraphIr should remain accepted");
        assert!(gen_out.contains("ACCEPTED"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn sbi_cli_graph_ir_structured_set_and_sequence_roundtrip_and_guards() {
        use numenomics_sbi::prism::{
            CouplingVisitSpec, CpuCompactMlpMember, CpuDualCouplingBlockMember,
            CpuDualCouplingEnsembleSnapshot, CpuDualCouplingMemberSnapshot, CpuLinearMember,
            CpuSeqConv1d, CpuSeqLinear, CpuSetLinear, CpuSetTransformerSnapshot,
            CpuSpectralSequenceSnapshot, ExportedFlowCore, ExportedStructuredEncoder,
            ExportedStructuredPosterior, GraphTopologyKind, IsotropicRmsScaler, NamedTensorBlob,
            Stage0MarginalTransport, SupportBoundSpec,
        };

        let dir = std::env::temp_dir().join(format!(
            "numenomics_cli_sbi_graph_ir_structured_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let zero_lin = |in_dim: usize, out_dim: usize| CpuLinearMember {
            in_dim,
            out_dim,
            weight: vec![0.0; in_dim * out_dim],
            bias: vec![0.0; out_dim],
        };
        let zero_set_lin = |in_dim: usize, out_dim: usize| CpuSetLinear {
            in_dim,
            out_dim,
            weight: vec![0.0; in_dim * out_dim],
            bias: vec![0.0; out_dim],
        };
        let zero_seq_lin = |in_dim: usize, out_dim: usize| CpuSeqLinear {
            in_dim,
            out_dim,
            weight: vec![0.0; in_dim * out_dim],
            bias: vec![0.0; out_dim],
        };

        let blk = CpuDualCouplingBlockMember {
            act_log_scale: vec![0.0, 0.0],
            act_bias: vec![0.0, 0.0],
            perm_fwd: vec![1, 0],
            perm_inv: vec![1, 0],
            d1: 1,
            d2: 1,
            net1: CpuCompactMlpMember {
                fc1: zero_lin(5, 4),
                fc2: zero_lin(4, 4),
                out: zero_lin(4, 2),
            },
            net2: CpuCompactMlpMember {
                fc1: zero_lin(5, 4),
                fc2: zero_lin(4, 4),
                out: zero_lin(4, 2),
            },
        };
        let flow = ExportedFlowCore::DualCouplingEnsemble(CpuDualCouplingEnsembleSnapshot {
            dim: 2,
            cond_dim: 4,
            stack_weights: vec![1.0],
            members: vec![CpuDualCouplingMemberSnapshot {
                blocks: vec![blk],
                mobius: None,
                low_rank_base: None,
            }],
        });

        let make_art = |cap: ArtifactCapability, post: &ExportedStructuredPosterior| {
            let parity = match cap {
                ArtifactCapability::NormalizedPosterior => ParityEvidence::LogDensity {
                    n_probe: 64,
                    n_nonfinite: 0,
                    median_nats: 1e-4,
                    p90_nats: 2e-4,
                    max_nats: 4e-4,
                    cpu32_median_nats: 1e-4,
                    cpu32_p90_nats: 2e-4,
                },
                ArtifactCapability::PosteriorSampler => ParityEvidence::SampleMap {
                    n_probe: 64,
                    n_nonfinite: 0,
                    max_scaled_diff: 1e-3,
                },
            };
            NumsbiArtifactV1 {
                provenance: NumsbiProvenanceV1 {
                    schema: NUMSBI_SCHEMA_V1.to_owned(),
                    artifact_id: "cli-structured-graph-ir".to_owned(),
                    model_id: "demo-structured-2d".to_owned(),
                    simulator_version: "v1".to_owned(),
                    backend: TrainBackendKind::BurnWgpuVulkan,
                    arch: GpuArchTier::NvidiaSm120Blackwell,
                    precision: TrainPrecisionMode::NativeF32,
                    burn_ge_023: false,
                    cuda_tf32_opt_out: false,
                    shared_autotune_cache: false,
                    capability: cap,
                    support_charts_fitted_in_f64: true,
                    calibration_computed_in_f64: true,
                    parity_evidence: parity,
                    grad_receipt: GradParityReceipt {
                        driver_build_id: "burn-0.22.1-wgpu".to_owned(),
                        op_families_checked: true,
                        full_batch_checked: true,
                        n_nonfinite: 0,
                        max_rel_err: 1e-4,
                    },
                },
                payload: ArtifactPayloadV1::GraphIr(TypedGraphIrArtifact {
                    topology: GraphTopologyKind::GmmCouplingFlow,
                    param_dim: 2,
                    causal_edges: Vec::new(),
                    coupling_visits: vec![
                        CouplingVisitSpec {
                            mask: vec![false, true],
                            edges: vec![(0, 1)],
                        },
                        CouplingVisitSpec {
                            mask: vec![true, false],
                            edges: vec![(1, 0)],
                        },
                    ],
                    required_inversion_depth: 2,
                    inversion_depth_executed: 2,
                    config_json: serde_json::to_string(post).unwrap(),
                    tensors: vec![NamedTensorBlob {
                        name: "ensemble.stack_weights".to_owned(),
                        shape: vec![1],
                        data: vec![1.0],
                    }],
                }),
            }
        };

        let scaler = IsotropicRmsScaler {
            mean: vec![0.0, 0.0],
            scale: vec![1.0, 1.0],
            used_isotropic: true,
            max_to_median_std_ratio: 1.0,
        };
        let stage0 = Stage0MarginalTransport {
            param_dim: 2,
            mean_u: vec![0.0, 0.0],
            chol_lower: vec![1.0, 0.0, 0.0, 1.0],
            log_det_whiten: 0.0,
        };
        let bounds = vec![
            SupportBoundSpec::Bounded { lo: 0.0, hi: 1.0 },
            SupportBoundSpec::Unbounded,
        ];

        let set_post = ExportedStructuredPosterior {
            param_dim: 2,
            obs_dim: 2,
            bounds: bounds.clone(),
            scaler: scaler.clone(),
            stage0: stage0.clone(),
            encoder: ExportedStructuredEncoder::SetTransformer(CpuSetTransformerSnapshot {
                item_dim: 2,
                embed_dim: 4,
                hidden_dim: 4,
                n_pma_heads: 2,
                use_goat_sink: true,
                use_reliability_logit: true,
                phi0: zero_set_lin(2, 4),
                phi1: zero_set_lin(4, 4),
                sab_blocks: Vec::new(),
                pma_keys: zero_set_lin(4, 2),
                reliability_gate: zero_set_lin(4, 2),
                goat_sink_logits: vec![0.0, 0.0],
                v_norm_gain: vec![1.0; 4],
                rho0: zero_set_lin(26, 4),
                rho1: zero_set_lin(4, 4),
            }),
            flow: flow.clone(),
        };

        let spectral_post = ExportedStructuredPosterior {
            param_dim: 2,
            obs_dim: 2,
            bounds,
            scaler,
            stage0,
            encoder: ExportedStructuredEncoder::SpectralSequence(CpuSpectralSequenceSnapshot {
                input_channels: 2,
                d_model: 4,
                n_heads: 2,
                window_half: 2,
                n_sinks: 1,
                n_freq_bins: 3,
                embed_dim: 4,
                use_fnse_lags: true,
                conv0: CpuSeqConv1d {
                    in_ch: 6,
                    out_ch: 4,
                    kernel_size: 3,
                    weight: vec![0.0; 4 * 6 * 3],
                    bias: vec![0.0; 4],
                },
                conv1: CpuSeqConv1d {
                    in_ch: 4,
                    out_ch: 4,
                    kernel_size: 3,
                    weight: vec![0.0; 4 * 4 * 3],
                    bias: vec![0.0; 4],
                },
                sink_tokens: vec![0.0; 4],
                q_proj: zero_seq_lin(4, 4),
                k_proj: zero_seq_lin(4, 4),
                v_proj: zero_seq_lin(4, 4),
                out_proj: zero_seq_lin(4, 4),
                rho0: zero_seq_lin(32, 4),
                rho1: zero_seq_lin(4, 4),
            }),
            flow,
        };

        let obs_path = dir.join("obs_ragged.json");
        fs::write(
            &obs_path,
            r#"{"y": [[0.1, -0.2], [0.4, 0.3], [-0.5, 0.7]]}"#,
        )
        .unwrap();
        let theta_path = dir.join("theta.json");
        fs::write(&theta_path, r#"{"theta": [[0.5, 0.0], [-0.2, 0.0]]}"#).unwrap();

        for (label, post, expected_enc) in [
            ("set", &set_post, "SetTransformer"),
            ("seq", &spectral_post, "SpectralSequence"),
        ] {
            let art_path = dir.join(format!("{label}.numsbi.json"));
            fs::write(
                &art_path,
                serde_json::to_string_pretty(&make_art(
                    ArtifactCapability::NormalizedPosterior,
                    post,
                ))
                .unwrap(),
            )
            .unwrap();

            let samp = run_cli(&s(&[
                "sbi",
                "sample",
                art_path.to_str().unwrap(),
                "--obs",
                obs_path.to_str().unwrap(),
                "--draws",
                "8",
                "--seed",
                "7",
                "--json",
            ]))
            .expect("structured GraphIr sample should succeed");
            let sv: Value = serde_json::from_str(&samp).unwrap();
            assert_eq!(sv["payload_kind"], "GraphIr");
            assert_eq!(sv["draws"].as_array().unwrap().len(), 8);
            assert_eq!(sv["log_qs"].as_array().unwrap().len(), 8);

            let lp = run_cli(&s(&[
                "sbi",
                "log-prob",
                art_path.to_str().unwrap(),
                "--obs",
                obs_path.to_str().unwrap(),
                "--theta",
                theta_path.to_str().unwrap(),
                "--json",
            ]))
            .expect("structured GraphIr log-prob should succeed");
            let lpv: Value = serde_json::from_str(&lp).unwrap();
            assert_eq!(lpv["payload_kind"], "GraphIr");
            assert_eq!(lpv["out_of_support_count"], 1);
            assert!(lpv["log_probs"][0].as_f64().unwrap().is_finite());
            assert_eq!(lpv["log_probs"][1], "-inf");

            let diag = run_cli(&s(&[
                "sbi",
                "diagnose",
                art_path.to_str().unwrap(),
                "--obs",
                obs_path.to_str().unwrap(),
                "--json",
            ]))
            .expect("structured GraphIr diagnose should succeed");
            let dv: Value = serde_json::from_str(&diag).unwrap();
            assert_eq!(dv["payload_kind"], "GraphIr");
            assert_eq!(dv["encoder_kind"], expected_enc);
            assert_eq!(dv["observation"]["n_items"], 3);
        }

        // Saturation guard fails closed with NUMSBI_SUPPORT_SATURATION
        let set_path = dir.join("set.numsbi.json");
        let sat_path = dir.join("sat_theta.json");
        fs::write(&sat_path, r#"{"theta": [[1e-300, 0.0]]}"#).unwrap();
        let sat_err = run_cli(&s(&[
            "sbi",
            "log-prob",
            set_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--theta",
            sat_path.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("saturated structured GraphIr query must fail closed");
        assert!(sat_err.contains("NUMSBI_SUPPORT_SATURATION"));

        // PosteriorSampler rejects log-prob
        let sampler_path = dir.join("set_sampler.numsbi.json");
        fs::write(
            &sampler_path,
            serde_json::to_string_pretty(&make_art(
                ArtifactCapability::PosteriorSampler,
                &set_post,
            ))
            .unwrap(),
        )
        .unwrap();
        let cap_err = run_cli(&s(&[
            "sbi",
            "log-prob",
            sampler_path.to_str().unwrap(),
            "--obs",
            obs_path.to_str().unwrap(),
            "--theta",
            theta_path.to_str().unwrap(),
            "--json",
        ]))
        .expect_err("PosteriorSampler structured GraphIr log-prob must fail closed");
        assert!(cap_err.contains("NUMSBI_CAPABILITY_VIOLATION"));

        let _ = fs::remove_dir_all(&dir);
    }
}
