//! Direct Stan / `brms` subset importer translating supported `.stan` programs
//! into canonical `ModelGraph` v2 IR and `.num` source without C++ or `stanc`.
//!
//! An import either keeps the Stan log density, up to a constant that does not
//! depend on parameters, or fails with a structured [`StanImportError`]. The
//! exact rules are in `LOWERING.md` next to this crate's manifest.
//!
//! Imported models are tagged with [`Evidence::Assumed`] attributing the
//! translation to `"stan-import"`.

#![forbid(unsafe_code)]

mod ast;
mod brms_helpers;
mod dims;
mod dists;
mod emit;
mod expr;
mod functions;
mod lexer;
mod order;
mod parser;
mod range;
mod reduce_sum;
mod refusal;
mod render;
mod translate;
mod unify;

use numenomics_model::{Evidence, Model};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use thiserror::Error;

/// Result of importing a Stan or `brms`-generated `.stan` model into Numenomics.
#[derive(Debug, Clone)]
pub struct ImportedStan {
    /// Compiled and Pass-0 validated `ModelGraph` v2 IR.
    pub model: Model,
    /// Canonically formatted `.num` source emitted by the importer.
    pub num_source: String,
    /// Provenance tag (always `Evidence::Assumed { by: "stan-import".into() }`).
    pub evidence: Evidence,
    /// Non-fatal translation notes (e.g. 1-based to 0-based index conversions,
    /// half-normal/half-cauchy truncation recognition).
    pub warnings: Vec<String>,
}

/// Errors produced when lexing, parsing, translating, or compiling a `.stan` model.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StanImportError {
    /// Lexical or syntactic error in the input Stan source.
    #[error("Stan parse error on line {line}: {message}")]
    Parse {
        /// 1-based source line number.
        line: usize,
        /// Human-readable error message.
        message: String,
    },
    /// Valid Stan construct outside the direct zero-`stanc` importer subset.
    #[error("unsupported Stan construct `{construct}` on line {line}: {hint}")]
    Unsupported {
        /// 1-based source line number.
        line: usize,
        /// Name of the unsupported construct (e.g. `"while"`, `"functions"`).
        construct: String,
        /// Actionable fallback or rewrite hint.
        hint: String,
    },
    /// The emitted `.num` source failed canonical formatting or IR compilation.
    #[error("failed to compile emitted .num model: {0}")]
    Compile(String),
}

/// Sanitizes a model name (such as a `.stan` file stem like `model`, `exp`, or
/// `8-schools`) into a valid, non-keyword, non-builtin `.num` identifier.
///
/// Replaces any character outside `[A-Za-z0-9_]` with `_`, maps empty names to
/// `imported_stan`, and prefixes leading ASCII digits or reserved `.num`
/// keywords / built-in callables with `m_`.
#[must_use]
pub fn sanitize_model_name(raw: &str) -> String {
    let mut sanitized: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() {
        return "imported_stan".to_owned();
    }
    if sanitized.as_bytes()[0].is_ascii_digit() {
        sanitized.insert_str(0, "m_");
    }
    if emit::is_reserved_model_name(&sanitized) {
        format!("m_{sanitized}")
    } else {
        sanitized
    }
}

/// Sanitizes a dotted `.num` module path (such as `demo.schools` or
/// `8-schools.model`) by sanitizing each `.`-separated segment with
/// [`sanitize_model_name`].
#[must_use]
pub fn sanitize_module_path(raw: &str) -> String {
    let segments: Vec<String> = raw
        .split('.')
        .filter(|seg| !seg.is_empty())
        .map(sanitize_model_name)
        .collect();
    if segments.is_empty() {
        "imported_stan".to_owned()
    } else {
        segments.join(".")
    }
}

/// Translates a supported Stan or `brms`-generated `.stan` source string into
/// canonical `.num` source and a validated `ModelGraph` v2 [`Model`].
///
/// # Errors
///
/// Returns [`StanImportError::Parse`] on syntax errors,
/// [`StanImportError::Unsupported`] on constructs outside the direct importer
/// subset, or [`StanImportError::Compile`] if the emitted `.num` fails
/// formatting or static validation.
pub fn import_stan(
    stan_source: &str,
    model_name: &str,
    module: Option<&str>,
) -> Result<ImportedStan, StanImportError> {
    let safe_name = sanitize_model_name(model_name);
    let mut program = parser::parse_stan(stan_source)?;
    reduce_sum::normalize(&mut program)?;
    let (raw_num, warnings) = emit::emit_num(&program, &safe_name, module)?;
    let num_source =
        format_source(&raw_num).map_err(|err| StanImportError::Compile(err.to_string()))?;
    let registry = ModuleRegistry::new();
    let model = compile_source(&num_source, &registry, Some(&safe_name))
        .map_err(|err| StanImportError::Compile(err.to_string()))?;
    Ok(ImportedStan {
        model,
        num_source,
        evidence: Evidence::Assumed {
            by: "stan-import".into(),
        },
        warnings,
    })
}
