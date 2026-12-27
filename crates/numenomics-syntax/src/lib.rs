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

    #[test]
    fn rejects_nested_plates_over_same_dim_issue_209() {
        let src = r"
model diag_bug[K](y: real[K, K]) {
    plate i in K {
        plate j in K {
            observe y[i, j] ~ normal(0, 1)
        }
    }
}
";
        let reg = ModuleRegistry::new();
        let err = compile_source(src, &reg, Some("diag_bug"))
            .expect_err("must reject nested plates over the same DimId");
        match err {
            CompileError::Lower(le) => {
                assert!(
                    le.message.contains("already-active dimension `K`"),
                    "unexpected message: {}",
                    le.message
                );
                assert!(
                    le.message.contains("K2: set"),
                    "expected actionable hint in message: {}",
                    le.message
                );
                let inner_offset = src.find("plate j in K").expect("inner plate in source");
                assert_eq!(
                    le.span.start as usize, inner_offset,
                    "span should point to inner nested plate"
                );
            }
            other => panic!("expected CompileError::Lower, got {other:?}"),
        }
    }

    #[test]
    fn rejects_implicit_and_submodel_and_scan_same_dim_nesting() {
        let reg = ModuleRegistry::new();

        // Implicit plate lifting over repeated square dim `real[K, K] ~ normal(0, 1)`
        let implicit_square = r"
model square_prior[K]() {
    w: real[K, K] ~ normal(0, 1)
}
";
        let err = compile_source(implicit_square, &reg, Some("square_prior"))
            .expect_err("must reject implicit plate lifting over duplicate dim K");
        assert!(
            matches!(err, CompileError::Lower(ref le) if le.message.contains("already-active dimension `K`")),
            "unexpected error: {err:?}"
        );

        // Explicit plate + implicit plate lifting over same dim K
        let mixed_plate = r"
model mixed_prior[K]() {
    plate i in K {
        w[i]: real[K] ~ normal(0, 1)
    }
}
";
        let err = compile_source(mixed_plate, &reg, Some("mixed_prior"))
            .expect_err("must reject explicit+implicit plate over duplicate dim K");
        assert!(
            matches!(err, CompileError::Lower(ref le) if le.message.contains("already-active dimension `K`")),
            "unexpected error: {err:?}"
        );

        // Cross-submodel nested plate over same dim K
        let cross_submodel = r"
model inner[M](x: real[M]) {
    plate j in M {
        a[j] ~ normal(x[j], 1)
    }
    return a
}

model outer[K](x: real[K]) {
    plate i in K {
        r = inner[K](x)
    }
}
";
        let err = compile_source(cross_submodel, &reg, Some("outer"))
            .expect_err("must reject nested same-dim plate across submodel call");
        assert!(
            matches!(err, CompileError::Lower(ref le) if le.message.contains("already-active dimension `M`")),
            "unexpected error: {err:?}"
        );

        // Scan nested inside plate over same seq dim
        let nested_scan = r"
model scan_in_plate[seq Time](x: real[Time, Time]) {
    plate t in Time {
        s = scan u in Time init 0.0 with |acc| { acc + x[t, u] }
        observe x[t, t] ~ normal(s, 1)
    }
}
";
        let err = compile_source(nested_scan, &reg, Some("scan_in_plate"))
            .expect_err("must reject scan nested in plate over same seq dim");
        assert!(
            matches!(err, CompileError::Lower(ref le) if le.message.contains("already-active plate/scan dimension `Time`")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn accepts_distinct_nested_plates_and_sibling_same_dim_plates() {
        let reg = ModuleRegistry::new();

        // Distinct nested dims J and K
        let distinct = r"
model distinct_nested[J, K](y: real[J, K]) {
    plate i in J {
        plate j in K {
            observe y[i, j] ~ normal(0, 1)
        }
    }
}
";
        let m = compile_source(distinct, &reg, Some("distinct_nested"))
            .expect("distinct nested dims J and K must compile");
        assert_eq!(m.factors.len(), 1);
        assert_eq!(m.factors[0].plates.len(), 2);
        assert_ne!(m.factors[0].plates[0], m.factors[0].plates[1]);

        // Sequential non-nested sibling plates over the same dim K
        let sibling = r"
model sibling_plates[K](y: real[K]) {
    plate i in K {
        a[i] ~ normal(0, 1)
    }
    plate j in K {
        observe y[j] ~ normal(a[j], 1)
    }
}
";
        compile_source(sibling, &reg, Some("sibling_plates"))
            .expect("non-nested sibling plates over the same dim K must compile");

        // Vector-valued distribution inside plate over same event dim (e.g. HMM transition matrix)
        let trans_matrix = r"
model hmm_trans[State](alpha: real[State]) {
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(alpha)
    }
}
";
        compile_source(trans_matrix, &reg, Some("hmm_trans"))
            .expect("simplex[State] ~ dirichlet inside plate State must compile");
    }

    #[test]
    fn rejects_return_escaping_plate_index_to_outer_plate() {
        let reg = ModuleRegistry::new();
        let escaping = r"
model pick[S](x: real[S]) {
    plate i in S {
        a = x[i]
        return a
    }
}

model caller[K](x: real[K], y: real[K]) {
    r = pick[K](x)
    plate j in K {
        observe y[j] ~ normal(r, 1)
    }
}
";
        let err = compile_source(escaping, &reg, Some("caller"))
            .expect_err("must reject return escaping PlateIndex out of plate");
        assert!(
            matches!(
                err,
                CompileError::Lower(ref le)
                    if le.message.contains("cannot escape plate index `i`")
            ),
            "unexpected error for escaping return inside plate: {err:?}"
        );
    }

    #[test]
    fn rejects_scalar_implicit_lifting_on_chol_corr_and_spd_with_tailored_hints() {
        let reg = ModuleRegistry::new();

        let bad_chol = r"
model bad_chol[K]() {
    v: chol_corr[K] ~ normal(0, 1)
}
";
        let err = compile_source(bad_chol, &reg, Some("bad_chol"))
            .expect_err("must reject chol_corr[K] ~ normal(0, 1) at compile time");
        assert!(
            matches!(
                err,
                CompileError::Lower(ref le)
                    if le.message.contains("lkj_corr_chol")
                        && !le.message.contains("K2: set")
            ),
            "expected tailored lkj_corr_chol hint for chol_corr, got: {err:?}"
        );

        let bad_spd = r"
model bad_spd[K]() {
    v: spd[K] ~ normal(0, 1)
}
";
        let err = compile_source(bad_spd, &reg, Some("bad_spd"))
            .expect_err("must reject spd[K] ~ normal(0, 1) at compile time");
        assert!(
            matches!(
                err,
                CompileError::Lower(ref le)
                    if le.message.contains("SPD")
                        && !le.message.contains("K2: set")
            ),
            "expected tailored SPD hint for spd, got: {err:?}"
        );
    }

    #[test]
    fn hygiene_rejects_caller_plate_var_capture_in_submodel_fn_and_dist_issue_212() {
        let reg = ModuleRegistry::new();

        let leaky_cases = [
            (
                "submodel",
                r"
model leaky[S](x: real[S]) {
    return x[k]
}
model caller[K](x: real[K], y: real[K]) {
    plate k in K {
        v = leaky[K](x)
        observe y[k] ~ normal(v, 1)
    }
}
",
            ),
            (
                "fn",
                r"
fn leaky(x) {
    return x[k]
}
model caller[K](x: real[K], y: real[K]) {
    plate k in K {
        observe y[k] ~ normal(leaky(x), 1)
    }
}
",
            ),
            (
                "dist",
                r"
dist leaky_norm(x) |y| {
    return -0.5 * (y - x[k]) ^ 2
}
model caller[K](x: real[K], y: real[K]) {
    plate k in K {
        observe y[k] ~ leaky_norm(x)
    }
}
",
            ),
        ];

        for (label, src) in leaky_cases {
            let err = compile_source(src, &reg, Some("caller")).expect_err(label);
            assert!(
                matches!(err, CompileError::Lower(ref le) if le.message.contains("unknown identifier `k`")),
                "expected unknown identifier `k` for leaky {label}, got: {err:?}"
            );
        }
    }

    #[test]
    fn hygiene_preserves_ir_hash_active_plate_check_and_scan_carry_shadowing_issue_212() {
        let reg = ModuleRegistry::new();

        // Duplicate active plate DimId detection (#209) still holds inside `fn` scans.
        let fn_nested_scan = r"
fn bad_scan(x) {
    return scan u in T init 0.0 with |acc| { acc + x[u] }
}
model caller[seq T](x: real[T], y: real[T]) {
    plate t in T {
        observe y[t] ~ normal(bad_scan(x), 1)
    }
}
";
        let err = compile_source(fn_nested_scan, &reg, Some("caller"))
            .expect_err("fn scan over caller's active plate dim T must still be rejected");
        assert!(
            matches!(
                err,
                CompileError::Lower(ref le)
                    if le.message.contains("already-active plate/scan dimension `T`")
            ),
            "expected duplicate active dim rejection inside fn, got: {err:?}"
        );

        // Parameter `k` vs `q` in submodel produces identical lowered Model IR hash.
        let sub_k = r"
model at[S](x: real[S], k: index[S]) {
    return x[k]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    plate k in K {
        v = at[K](x, g[k])
        observe y[k] ~ normal(v, 1)
    }
}
";
        let sub_q = r"
model at[S](x: real[S], q: index[S]) {
    return x[q]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    plate k in K {
        v = at[K](x, g[k])
        observe y[k] ~ normal(v, 1)
    }
}
";
        let mk = compile_source(sub_k, &reg, Some("caller")).expect("compile sub_k");
        let mq = compile_source(sub_q, &reg, Some("caller")).expect("compile sub_q");
        assert_eq!(
            mk.content_hash(),
            mq.content_hash(),
            "renaming submodel parameter `k` -> `q` must yield identical Model IR"
        );

        // Scan carry variable named `k` cleanly shadows outer `plate k in K`.
        let scan_carry_shadow = r"
model carry_shadow[K, seq T](x: real[K], w: real[T], y: real[K]) {
    plate k in K {
        s = scan t in T init x[k] with |k| { k + w[t] }
        observe y[k] ~ normal(s, 1)
    }
}
";
        compile_source(scan_carry_shadow, &reg, Some("carry_shadow"))
            .expect("scan carry variable `k` must shadow outer plate index `k`");
    }
}
