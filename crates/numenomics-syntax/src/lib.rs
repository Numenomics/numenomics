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
pub use lower::{LowerError, ModuleRegistry, is_builtin_callable_name, lower_file};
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

    #[test]
    #[allow(clippy::too_many_lines)]
    fn submodel_propagates_missing_masks_issue_224() {
        use numenomics_model::{DistModifier, FactorKind, FactorRole};

        let reg = ModuleRegistry::new();

        // 1. Passing `x: real[K] | mi(q)` into a submodel observing `v[j]` must attach `Mi`.
        let src_vec = r"
model obs_sub[S](v: real[S]) {
    mu ~ normal(0, 5)
    plate j in S {
        observe v[j] ~ normal(mu, 1)
    }
    return mu
}
model caller[K](q: bool[K], x: real[K] | mi(q)) {
    m = obs_sub[K](x)
    emit mu_out = m
}
";
        let m_vec = compile_source(src_vec, &reg, Some("caller")).expect("compile vec mi submodel");
        let obs_factor = m_vec
            .factors
            .iter()
            .find(|f| {
                matches!(
                    f.kind,
                    FactorKind::Dist {
                        role: FactorRole::Observed,
                        ..
                    }
                )
            })
            .expect("observed factor");
        assert!(
            matches!(obs_factor.modifier, Some(DistModifier::Mi { .. })),
            "expected synthesized Mi modifier in submodel observe, got: {:?}",
            obs_factor.modifier
        );

        // 2. Passing gathered `x[i]` into a scalar submodel observing `v` must also attach `Mi`.
        let src_gathered = r"
model obs_scalar(v: real, mu: real) {
    observe v ~ normal(mu, 1)
    return mu
}
model caller[K](q: bool[K], x: real[K] | mi(q)) {
    mu ~ normal(0, 5)
    plate i in K {
        _s = obs_scalar(x[i], mu)
    }
}
";
        let m_g =
            compile_source(src_gathered, &reg, Some("caller")).expect("compile gathered mi sub");
        let obs_g = m_g
            .factors
            .iter()
            .find(|f| {
                matches!(
                    f.kind,
                    FactorKind::Dist {
                        role: FactorRole::Observed,
                        ..
                    }
                )
            })
            .expect("observed factor");
        assert!(
            matches!(obs_g.modifier, Some(DistModifier::Mi { .. })),
            "expected synthesized Mi modifier for gathered arg in submodel, got: {:?}",
            obs_g.modifier
        );

        // 3. Two-level nested submodel forwarding `x` preserves `Mi`.
        let src_nested = r"
model inner[S](w: real[S]) {
    mu ~ normal(0, 5)
    plate j in S {
        observe w[j] ~ normal(mu, 1)
    }
    return mu
}
model middle[S](v: real[S]) {
    r = inner[S](v)
    return r
}
model caller[K](q: bool[K], x: real[K] | mi(q)) {
    m = middle[K](x)
    emit mu_out = m
}
";
        let m_nested =
            compile_source(src_nested, &reg, Some("caller")).expect("compile nested mi sub");
        let obs_n = m_nested
            .factors
            .iter()
            .find(|f| {
                matches!(
                    f.kind,
                    FactorKind::Dist {
                        role: FactorRole::Observed,
                        ..
                    }
                )
            })
            .expect("observed factor");
        assert!(
            matches!(obs_n.modifier, Some(DistModifier::Mi { .. })),
            "expected synthesized Mi modifier through nested submodels, got: {:?}",
            obs_n.modifier
        );

        // 4. Shared ExprId non-aliasing & non-clobbering: `sub(q, v, v)` attaches `mi(q)` ONLY
        // to annotated `a`, never to unannotated `b`; `sub(q1, v, q2, v)` keeps distinct masks.
        let src_non_alias = r"
model sub_pair[S](q: bool[S], a: real[S] | mi(q), b: real[S]) {
    mu ~ normal(0, 5)
    plate j in S {
        observe a[j] ~ normal(mu, 1)
        observe b[j] ~ normal(mu, 1)
    }
    return mu
}
model caller[K](q: bool[K], x: real[K]) {
    v = x
    _r = sub_pair[K](q, v, v)
}
";
        let m_na =
            compile_source(src_non_alias, &reg, Some("caller")).expect("compile non-alias sub");
        let obs_factors: Vec<_> = m_na
            .factors
            .iter()
            .filter(|f| {
                matches!(
                    f.kind,
                    FactorKind::Dist {
                        role: FactorRole::Observed,
                        ..
                    }
                )
            })
            .collect();
        assert_eq!(obs_factors.len(), 2);
        assert!(
            matches!(obs_factors[0].modifier, Some(DistModifier::Mi { .. })),
            "annotated formal `a` must receive Mi modifier"
        );
        assert!(
            obs_factors[1].modifier.is_none(),
            "unannotated sibling `b` sharing ExprId must NOT inherit `a`'s Mi modifier, got: {:?}",
            obs_factors[1].modifier
        );

        // 5. Combined caller + submodel `| mi` merges both masks via `MapOp::Or` (never drops caller mask),
        // and deterministic alias `w = v` outside a plate preserves the combined mask.
        let src_combined = r"
model sub_or[S](q_s: bool[S], v: real[S] | mi(q_s)) {
    w = v
    mu ~ normal(0, 5)
    plate j in S {
        observe w[j] ~ normal(mu, 1)
    }
    return mu
}
model caller[K](q_c: bool[K], q_s: bool[K], x: real[K] | mi(q_c)) {
    _r = sub_or[K](q_s, x)
}
";
        let m_or = compile_source(src_combined, &reg, Some("caller")).expect("compile combined or");
        let obs_or = m_or
            .factors
            .iter()
            .find(|f| {
                matches!(
                    f.kind,
                    FactorKind::Dist {
                        role: FactorRole::Observed,
                        ..
                    }
                )
            })
            .expect("observed factor");
        let Some(DistModifier::Mi { is_missing }) = obs_or.modifier else {
            panic!("expected combined Mi modifier, got {:?}", obs_or.modifier);
        };
        assert!(
            matches!(
                m_or.exprs.get(is_missing).map(|n| &n.kind),
                Some(numenomics_model::ExprKind::Map {
                    op: numenomics_model::MapOp::Or,
                    ..
                })
            ),
            "expected MapOp::Or combining caller and submodel masks"
        );

        // 6. Out-of-order 2D `| mi` indexing: `x[k, j]` on `x: real[J, K] | mi(q)` gathers both
        // `K` (occurrence 0, at position 1) and `J` (occurrence 0, at position 0) on `q`.
        let src_2d_ooo = r"
model ooo_2d[J, K](q: bool[J, K], x: real[J, K] | mi(q)) {
    mu ~ normal(0, 5)
    plate j in J {
        plate k in K {
            observe x[k, j] ~ normal(mu, 1)
        }
    }
}
";
        let m_ooo = compile_source(src_2d_ooo, &reg, Some("ooo_2d")).expect("compile 2d ooo mi");
        let obs_ooo = m_ooo
            .factors
            .iter()
            .find(|f| {
                matches!(
                    f.kind,
                    FactorKind::Dist {
                        role: FactorRole::Observed,
                        ..
                    }
                )
            })
            .expect("observed factor");
        let Some(DistModifier::Mi {
            is_missing: mask_expr,
        }) = obs_ooo.modifier
        else {
            panic!("expected Mi modifier on 2D out-of-order observe");
        };
        assert!(
            matches!(
                m_ooo.exprs.get(mask_expr).map(|n| &n.kind),
                Some(numenomics_model::ExprKind::Gather { source, .. })
                    if matches!(
                        m_ooo.exprs.get(*source).map(|n| &n.kind),
                        Some(numenomics_model::ExprKind::Gather { .. })
                    )
            ),
            "out-of-order `x[k, j]` must produce nested Gather on both K and J of `q`"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn dotted_paths_respect_lexical_scope_issue_224() {
        let reg = ModuleRegistry::new();

        // Legitimate lexical access: caller reads `v.z` from its own submodel binding `v`.
        let valid = r"
model sub1() {
    z ~ normal(0, 1)
    return z
}
model caller(y: real) {
    v = sub1()
    observe y ~ normal(v.z, 1)
}
";
        compile_source(valid, &reg, Some("caller")).expect("lexical v.z in caller must succeed");

        // Hygiene violation 1: sibling submodel tries to read caller's `v.z`.
        let sibling_leak = r"
model sub1() {
    z ~ normal(0, 1)
    return z
}
model sub2() {
    return v.z
}
model caller(y: real) {
    v = sub1()
    w = sub2()
    observe y ~ normal(w, 1)
}
";
        let err = compile_source(sibling_leak, &reg, Some("caller"))
            .expect_err("sibling submodel must not read caller's `v.z`");
        assert!(
            matches!(err, CompileError::Lower(ref le) if le.message.contains("unknown path `v.z`")),
            "expected unknown path `v.z`, got: {err:?}"
        );

        // Hygiene violation 2: `fn` tries to read caller's `v.z`.
        let fn_leak = r"
fn leak(x) {
    return x + v.z
}
model sub1() {
    z ~ normal(0, 1)
    return z
}
model caller(y: real) {
    v = sub1()
    observe y ~ normal(leak(1.0), 1)
}
";
        let err = compile_source(fn_leak, &reg, Some("caller"))
            .expect_err("fn must not read caller's `v.z`");
        assert!(
            matches!(err, CompileError::Lower(ref le) if le.message.contains("unknown path `v.z`")),
            "expected unknown path `v.z`, got: {err:?}"
        );

        // Hygiene violation 3: `dist` tries to read caller's `v.z`.
        let dist_leak = r"
dist bad_dist(s) |y| {
    return -0.5 * ((y - v.z) / s) * ((y - v.z) / s)
}
model sub1() {
    z ~ normal(0, 1)
    return z
}
model caller(y: real) {
    v = sub1()
    observe y ~ bad_dist(1.0)
}
";
        let err = compile_source(dist_leak, &reg, Some("caller"))
            .expect_err("dist must not read caller's `v.z`");
        assert!(
            matches!(err, CompileError::Lower(ref le) if le.message.contains("unknown path `v.z`")),
            "expected unknown path `v.z`, got: {err:?}"
        );

        // Legitimate nested lexical access: `outer` reads `a.b.z` through nested submodels,
        // while a sibling submodel cannot read `a.b.z`.
        let valid_nested = r"
model inner() {
    z ~ normal(0, 1)
    return z
}
model mid() {
    b = inner()
    return b
}
model caller(y: real) {
    a = mid()
    observe y ~ normal(a.b.z, 1)
}
";
        compile_source(valid_nested, &reg, Some("caller"))
            .expect("lexical nested `a.b.z` in caller must succeed");

        let nested_leak = r"
model inner() {
    z ~ normal(0, 1)
    return z
}
model mid() {
    b = inner()
    return b
}
model other() {
    return a.b.z
}
model caller(y: real) {
    a = mid()
    w = other()
    observe y ~ normal(w, 1)
}
";
        let err = compile_source(nested_leak, &reg, Some("caller"))
            .expect_err("sibling submodel must not read caller's nested `a.b.z`");
        assert!(
            matches!(err, CompileError::Lower(ref le) if le.message.contains("unknown path `a.b.z`")),
            "expected unknown path `a.b.z`, got: {err:?}"
        );

        // Shadowing `v` with a plain scalar must invalidate `v.z`.
        let shadowed = r"
model sub1() {
    z ~ normal(0, 1)
    return z
}
model caller(y: real) {
    v = sub1()
    v = 1.0
    observe y ~ normal(v.z, 1)
}
";
        let err = compile_source(shadowed, &reg, Some("caller"))
            .expect_err("shadowed `v` must not resolve `v.z`");
        assert!(
            matches!(err, CompileError::Lower(ref le) if le.message.contains("unknown path `v.z`")),
            "expected unknown path `v.z`, got: {err:?}"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn duplicate_header_binders_rejected_issue_224() {
        let reg = ModuleRegistry::new();

        for (label, src, expected) in [
            (
                "dist param conflicts with value",
                r"
dist d(v) |v| {
    return -0.5 * v * v
}
model m(y: real) {
    observe y ~ d(1.0)
}
",
                "duplicate binder `v` in `dist d`",
            ),
            (
                "dist duplicate params",
                r"
dist d(a, a) |y| {
    return -0.5 * (y - a) * (y - a)
}
model m(y: real) {
    observe y ~ d(1.0, 2.0)
}
",
                "duplicate parameter `a` in `dist d`",
            ),
            (
                "fn duplicate params",
                r"
fn f(x, x) {
    return x
}
model m(y: real) {
    mu ~ normal(0, 1)
    observe y ~ normal(f(mu, 1.0), 1)
}
",
                "duplicate parameter `x` in `fn f`",
            ),
            (
                "model duplicate params",
                r"
model m(x: real, x: real) {
    mu ~ normal(0, 1)
    observe x ~ normal(mu, 1)
}
",
                "duplicate parameter `x` in model `m`",
            ),
            (
                "submodel duplicate params",
                r"
model sub(a: real, a: real) {
    return a
}
model caller(y: real) {
    v = sub(y, y)
    observe y ~ normal(v, 1)
}
",
                "duplicate parameter `a` in submodel `sub`",
            ),
            (
                "model duplicate dims",
                r"
model m[K, K](y: real[K]) {
    mu ~ normal(0, 1)
    plate i in K {
        observe y[i] ~ normal(mu, 1)
    }
}
",
                "duplicate dimension `K` in model `m`",
            ),
            (
                "model param conflicts with dim",
                r"
model m[K](K: real[K]) {
    mu ~ normal(0, 1)
    plate i in K {
        observe K[i] ~ normal(mu, 1)
    }
}
",
                "parameter `K` conflicts with dimension `K` in model `m`",
            ),
            (
                "submodel param conflicts with dim",
                r"
model sub[S](S: real) {
    return S
}
model caller[K](y: real) {
    v = sub[K](y)
    observe y ~ normal(v, 1)
}
",
                "parameter `S` conflicts with dimension `S` in submodel `sub`",
            ),
        ] {
            let err = compile_source(src, &reg, None)
                .expect_err(&format!("{label}: duplicate binder must be rejected"));
            assert!(
                matches!(err, CompileError::Lower(ref le) if le.message.contains(expected)),
                "{label}: expected `{expected}`, got: {err:?}"
            );
        }
    }

    #[test]
    fn unindexed_latent_prior_and_custom_observe_param_rejected_issue_250() {
        let reg = ModuleRegistry::new();

        // 1. Unindexed built-in latent prior inside `plate` -> N16 PlateMismatch.
        let src_plate_builtin = r"
model plate_typo[School](y: real[School]) {
    mu ~ normal(0, 5)
    plate g in School {
        beta ~ normal(mu, 1)
        observe y[g] ~ normal(beta, 1)
    }
}
";
        let err = compile_source(src_plate_builtin, &reg, None)
            .expect_err("unindexed latent prior inside plate must fail with PlateMismatch");
        assert!(
            matches!(
                err,
                CompileError::Check(ref errs)
                    if errs.iter().any(|e| e.kind == numenomics_model::CheckErrorKind::PlateMismatch)
            ),
            "expected PlateMismatch, got: {err:?}"
        );

        // 2. Unindexed custom `dist` latent prior inside `plate` -> N16 PlateMismatch.
        let src_plate_custom = r"
dist custom_prior(mu: real) |x| {
    return -0.5 * (x - mu) * (x - mu)
}
model plate_custom[School](y: real[School]) {
    mu ~ normal(0, 5)
    plate g in School {
        beta ~ custom_prior(mu)
        observe y[g] ~ normal(beta, 1)
    }
}
";
        let err = compile_source(src_plate_custom, &reg, None)
            .expect_err("unindexed custom latent prior inside plate must fail with PlateMismatch");
        assert!(
            matches!(
                err,
                CompileError::Check(ref errs)
                    if errs.iter().any(|e| e.kind == numenomics_model::CheckErrorKind::PlateMismatch)
            ),
            "expected PlateMismatch for custom prior, got: {err:?}"
        );

        // 3. `observe <param> ~ custom_dist(...)` -> N14 StageViolation.
        let src_obs_param = r"
dist custom_pen(tau: positive) |x| {
    return -0.5 * tau * x * x
}
model bad_obs[Obs](y: real[Obs]) {
    a ~ normal(0, 5)
    tau: positive ~ exponential(1)
    observe a ~ custom_pen(tau)
    plate i in Obs {
        observe y[i] ~ normal(a, 1.0)
    }
}
";
        let err = compile_source(src_obs_param, &reg, None)
            .expect_err("observe <param> ~ custom_dist must fail with StageViolation");
        assert!(
            matches!(
                err,
                CompileError::Check(ref errs)
                    if errs.iter().any(|e| e.kind == numenomics_model::CheckErrorKind::StageViolation)
            ),
            "expected StageViolation, got: {err:?}"
        );

        // 4. Legitimate plated latent prior & data-stage custom observe still pass.
        let src_valid = r"
dist custom_lik(mu: real) |x| {
    return -0.5 * (x - mu) * (x - mu)
}
model valid[School](y: real[School]) {
    mu ~ normal(0, 5)
    plate g in School {
        beta[g] ~ normal(mu, 1)
        observe y[g] ~ custom_lik(beta[g])
    }
}
";
        compile_source(src_valid, &reg, None).expect("valid plated prior & custom observe");
    }

    #[test]
    fn deeply_nested_parens_returns_syntax_error_issue_252() {
        let open = "(".repeat(5_000);
        let close = ")".repeat(5_000);
        let src = format!(
            "model m[A](y: real[A]) {{ mu ~ normal({open}0{close}, 1)\n plate i in A {{ observe y[i] ~ normal(mu, 1) }} }}"
        );
        let err = parse_file(&src, FileId(0))
            .expect_err("5000 nested parens must return a clean ParseError instead of aborting");
        assert!(
            matches!(err, ParseError::Syntax { ref message, .. } if message.contains("maximum parse nesting depth")),
            "expected nesting depth ParseError, got: {err:?}"
        );
    }

    #[test]
    fn model_named_after_builtin_does_not_shadow_or_recurse() {
        let reg = ModuleRegistry::new();
        let src_0d = r"
model exp(y: real) {
    a ~ normal(0, 1)
    s = exp(a)
    observe y ~ normal(0, s)
}
";
        let m0 = compile_source(src_0d, &reg, Some("exp"))
            .expect("0-dim model named `exp` calling `s = exp(a)` must compile cleanly");
        assert_eq!(m0.name, "exp");

        let src_1d = r"
model exp[N](y: real[N]) {
    a ~ normal(0, 1)
    s = exp(a)
    plate n in N {
        observe y[n] ~ normal(0, s)
    }
}
";
        let m1 = compile_source(src_1d, &reg, Some("exp"))
            .expect("1-dim model named `exp` calling `s = exp(a)` must compile cleanly");
        assert_eq!(m1.name, "exp");
    }

    #[test]
    fn recursive_submodel_returns_clean_lower_error_instead_of_stack_overflow() {
        let reg = ModuleRegistry::new();
        let self_rec = r"
model loop_m(x: real) {
    y = loop_m(x)
    return y
}
";
        let err = compile_source(self_rec, &reg, Some("loop_m"))
            .expect_err("self-recursive model must return a clean LowerError");
        assert!(
            matches!(err, CompileError::Lower(ref e) if e.message.contains("recursive submodel call cycle")),
            "expected recursive submodel cycle error, got: {err:?}"
        );

        let mutual_rec = r"
model ping(x: real) {
    y = pong(x)
    return y
}
model pong(x: real) {
    y = ping(x)
    return y
}
";
        let err_m = compile_source(mutual_rec, &reg, Some("ping"))
            .expect_err("mutually recursive submodels must return a clean LowerError");
        assert!(
            matches!(err_m, CompileError::Lower(ref e) if e.message.contains("recursive submodel call cycle")),
            "expected recursive submodel cycle error, got: {err_m:?}"
        );
    }

    /// #270: the built-in used to win silently, so `pow(t, 2.0)` was `t^2` instead of `t + 2`.
    #[test]
    fn definitions_named_like_a_builtin_are_refused() {
        for name in [
            "pow",
            "exp",
            "sum",
            "select",
            "zeros",
            "rbf",
            "diag",
            "softmax",
            "vec_like",
            "normal_lpdf",
            "normal_rng",
            "ode_rk45_sir",
        ] {
            let src = format!(
                "fn {name}(x, y) {{ x + y }}\nmodel m() {{\n    t ~ normal(0, 1)\n    potential(t) += {name}(t, 2.0)\n}}\n"
            );
            let err = compile_source(&src, &ModuleRegistry::new(), None).expect_err(name);
            let CompileError::Parse(ParseError::Syntax { span, message }) = err else {
                panic!("expected a parse error for `fn {name}`, got {err:?}");
            };
            assert!(
                message.contains(&format!("`fn {name}`")) && message.contains("built-in"),
                "{message}"
            );
            assert_eq!(&src[span.start as usize..span.end as usize], name);
        }
        for name in ["normal", "kumaraswamy", "flat"] {
            let src = format!("dist {name}(m) |y| {{ -(y - m)^2 }}\n");
            let err = parse_file(&src, FileId(0)).expect_err(name).to_string();
            assert!(
                err.contains(&format!("`dist {name}`")) && err.contains("built-in"),
                "{err}"
            );
        }
    }

    /// A `fn` and a `dist` live in different namespaces, and `model` names never shadow.
    #[test]
    fn definitions_that_no_builtin_hides_are_accepted() {
        let src = r"
fn beta(x) { 2 * x }
dist exp(r) |y| { log(r) - r * y }
model m(y: real) {
    t: positive ~ exp(1.5)
    observe y ~ normal(beta(t), 1)
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        assert_eq!(model.factors.len(), 2);
    }

    #[test]
    fn custom_dist_elementwise_on_ordered_and_simplex_and_helper_fn_parity() {
        let reg = ModuleRegistry::new();

        // 1. Elementwise custom `dist` on `ordered[K]` and `simplex[K]` must keep compiling
        //    with implicit plate lifting over `K` (no N16 PlateMismatch regression).
        let ordered_simplex_src = r"
dist my_normal(mu: real, sigma: positive) |x| {
    return -0.5 * ((x - mu) / sigma)^2 - log(sigma)
}

model elemwise_constrained[K](y: real[K]) {
    mu: ordered[K] ~ my_normal(0, 5)
    p: simplex[K] ~ my_normal(0.5, 1.0)
    plate i in K {
        observe y[i] ~ normal(mu[i] + p[i], 1.0)
    }
}
";
        let m = compile_source(ordered_simplex_src, &reg, Some("elemwise_constrained"))
            .expect("elementwise custom dist on ordered/simplex must compile cleanly");
        assert_eq!(m.name, "elemwise_constrained");

        // 2. Helper `fn` containing `sum(v) * sum(v)` called from custom `dist` must lower
        //    identically to inline `sum(v) * sum(v)` (unplated tensor value, identical IR hash).
        let inline_src = r"
dist pen_sum() |v| {
    return -0.5 * sum(v) * sum(v)
}

model pen_m[K](y: real[K]) {
    theta: real[K] ~ pen_sum()
    plate i in K {
        observe y[i] ~ normal(theta[i], 1.0)
    }
}
";
        let helper_src = r"
fn sum_sq_pen(v) {
    return -0.5 * sum(v) * sum(v)
}

dist pen_sum() |v| {
    return sum_sq_pen(v)
}

model pen_m[K](y: real[K]) {
    theta: real[K] ~ pen_sum()
    plate i in K {
        observe y[i] ~ normal(theta[i], 1.0)
    }
}
";
        let m_inline = compile_source(inline_src, &reg, Some("pen_m"))
            .expect("inline sum(v)*sum(v) custom dist");
        let m_helper = compile_source(helper_src, &reg, Some("pen_m"))
            .expect("helper fn sum(v)*sum(v) custom dist");
        assert_eq!(
            m_inline.factors[0].plates, m_helper.factors[0].plates,
            "helper fn and inline custom dist must have identical plate structure"
        );
        assert!(
            m_helper.factors[0].plates.is_empty(),
            "tensor-reducing custom dist via helper fn must not be implicitly plated"
        );
        assert_eq!(
            m_inline.content_hash(),
            m_helper.content_hash(),
            "helper fn and inline custom dist must lower to identical canonical IR"
        );

        // 3. Purely scalar helper `fn` inside custom `dist` still gets implicit plate lifting.
        let scalar_helper_src = r"
fn sq(x) {
    return x * x
}

dist sq_norm(mu) |x| {
    return -0.5 * sq(x - mu)
}

model scalar_helper_m[K](y: real[K]) {
    mu: ordered[K] ~ sq_norm(0)
    plate i in K {
        observe y[i] ~ normal(mu[i], 1.0)
    }
}
";
        let m_scalar = compile_source(scalar_helper_src, &reg, Some("scalar_helper_m"))
            .expect("scalar helper fn in custom dist must still lift implicitly");
        assert_eq!(
            m_scalar.factors[0].plates.len(),
            1,
            "scalar custom dist via helper fn must be implicitly plated over K"
        );

        // 4. Elementwise `inv(x)` in a custom `dist` is scalar MapOp::Inv, NOT a tensor op,
        //    so `v: positive[K] ~ inv_dist(...)` must implicitly plate over K cleanly.
        let inv_src = r"
dist inv_gamma_like(a: positive, b: positive) |x| {
    return -(a + 1.0) * log(x) - b * inv(x)
}

model inv_plated[K](y: real[K]) {
    v: positive[K] ~ inv_gamma_like(2.0, 1.0)
    plate i in K {
        observe y[i] ~ normal(0.0, v[i])
    }
}
";
        let m_inv = compile_source(inv_src, &reg, Some("inv_plated"))
            .expect("custom dist using elementwise inv(x) on positive[K] must compile");
        assert_eq!(
            m_inv.factors[0].plates.len(),
            1,
            "elementwise inv(x) custom dist must be implicitly plated over K"
        );
    }
}
