//! Standalone `.num` surface language: lexer, parser, canonical formatter,
//! and hygienic module/submodel resolver lowering into `numenomics_model::Model`.

#![forbid(unsafe_code)]

pub mod ast;
pub mod format;
pub mod lexer;
pub mod lower;
pub mod parser;

pub use ast::{DistDef, FnDef, FnParam, FnStmt, ModelDef, SourceFile};
pub use format::{format_file, format_source};
pub use lexer::{Comment, LexError, Token, TokenKind, lex, scan_comments};
pub use lower::{LowerError, ModuleRegistry, lower_file};
pub use numenomics_model::{CheckError, FileId, Model, check_model};
pub use parser::{ParseError, parse_file};

use thiserror::Error;

/// Unified compilation error from `.num` source text to validated `ModelGraph` v2 IR.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CompileError {
    /// Lexical or syntactic error.
    #[error(transparent)]
    Parse(#[from] ParseError),
    /// Module resolution or IR lowering error.
    #[error(transparent)]
    Lower(#[from] LowerError),
    /// Pass 0 static type/stage/dim/support errors.
    #[error("type-check failed with {} error(s): {}", .0.len(), .0[0])]
    Check(Vec<CheckError>),
}

/// Parses, hygienically lowers, and Pass-0 validates a `.num` source string.
///
/// # Errors
/// Returns [`CompileError`] on parse, lowering, or static validation failures.
pub fn compile_source(
    source: &str,
    registry: &ModuleRegistry,
    entry_model: Option<&str>,
) -> Result<Model, CompileError> {
    let ast = parse_file(source, FileId(0))?;
    let model = lower_file(&ast, registry, entry_model)?;
    check_model(&model).map_err(CompileError::Check)?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RFC_SCHOOLS: &str = r"
module hierarchy

model varying_intercept[Group](mu: real) {
    tau: positive ~ exponential(1)
    plate g in Group {
        alpha[g] ~ normal(mu, tau)
    }
    return alpha
}

model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ student_t(4, 0, 5)
    sigma: positive ~ exponential(1)
    a = varying_intercept[School](mu)

    plate i in Obs {
        observe y[i] ~ normal(a[school[i]], sigma)
    }
    emit school_mean = a
}
";

    #[test]
    fn rfc_example_parses_formats_lowers_and_roundtrips_identical_hash() {
        let reg = ModuleRegistry::new();
        let m1 = compile_source(RFC_SCHOOLS, &reg, Some("schools")).expect("compile RFC example");
        let formatted = format_source(RFC_SCHOOLS).expect("format RFC example");
        let formatted_again = format_source(&formatted).expect("format idempotent");
        assert_eq!(formatted, formatted_again, "formatter must be idempotent");

        let m2 = compile_source(&formatted, &reg, Some("schools")).expect("recompile formatted");
        assert_eq!(
            m1.content_hash(),
            m2.content_hash(),
            "formatter round-trip must produce byte-identical Model IR hash"
        );
        assert!(m1.var_by_name("a.tau").is_some());
        assert!(m1.var_by_name("a.alpha").is_some());
    }

    #[test]
    fn hygienic_cross_module_import_and_multiple_instantiations() {
        let lib_src = r"
module stats.priors

model varying_intercept[Group](mu: real) {
    tau: positive ~ half_normal(2)
    plate g in Group {
        alpha[g] ~ normal(mu, tau)
    }
    return alpha
}
";
        let main_src = r"
import stats.priors as p

model two_groups[G1, G2, Obs](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    y: real[Obs]
) {
    mu ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    a = p.varying_intercept[G1](mu)
    b = p.varying_intercept[G2](0)
    plate i in Obs {
        observe y[i] ~ normal(a[g1[i]] + b[g2[i]], sigma)
    }
}
";
        let mut reg = ModuleRegistry::new();
        reg.register(parse_file(lib_src, FileId(1)).expect("parse lib"));

        let model = compile_source(main_src, &reg, Some("two_groups")).expect("compile");
        assert!(model.var_by_name("a.tau").is_some());
        assert!(model.var_by_name("a.alpha").is_some());
        assert!(model.var_by_name("b.tau").is_some());
        assert!(model.var_by_name("b.alpha").is_some());
    }
}
