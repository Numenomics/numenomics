//! Pass 1 floating-point stabilization: every rule fires, keeps the value where the original
//! expression is accurate, repairs it where it is not, and leaves a certificate that only the
//! rewrite it describes satisfies.

use numenomics_model::{
    Atom, Constrained, DecisionStatus, Density, DimId, Evidence, ExprId, ExprKind, FactorKind,
    FactorRole, KernelKind, Literal, MapOp, Model, Outcome, Posterior, SourceSpan,
};
use numenomics_passes::{
    BoundData, CertError, CertWitness, CompileOptions, FpRewriteRule, FpRewriteSite,
    FpStabilizeRewrite, FpStabilizeWitness, RULE_FP_STABILIZE, RULE_LOGQUAD_BLOCK_DIAG,
    ReducedPosterior, RewriteCertificate, THEOREM_FP_STABILIZE, THEOREM_NON_CENTER,
    compile_black_box, compile_plan, eliminate_block_diag_logquad, stabilize_fp_expressions,
    verify_certificate,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::f64::consts::LN_2;

fn compile(source: &str) -> Model {
    compile_source(source, &ModuleRegistry::new(), None).expect("compile")
}

/// A model whose log-density is `body` alone: the priors only declare the parameters.
fn potential(body: &str) -> Model {
    let mut model = compile(&format!(
        r"
model m() {{
    x ~ normal(0, 1)
    a ~ normal(0, 1)
    b ~ normal(0, 1)
    p: unit ~ beta(1, 1)
    {body}
}}
"
    ));
    model
        .factors
        .retain(|f| matches!(f.kind, FactorKind::Potential { .. }));
    model
}

fn expression(expr: &str) -> Model {
    potential(&format!("potential(x, a, b, p) += {expr}"))
}

fn stabilize(model: &Model) -> FpStabilizeRewrite {
    let pre = model.to_constrained_density();
    let out = stabilize_fp_expressions(&pre)
        .expect("certified")
        .expect("fires");
    verify_certificate(&pre, &out.rewrite.post, &out.certificate).expect("replay");
    out
}

/// The model that `density` describes, for the reference interpreter.
fn with_density(model: &Model, density: &Density<Constrained>) -> Model {
    let mut out = model.clone();
    out.exprs = density.exprs.clone();
    out.factors.clone_from(&density.factors);
    for var in &density.deterministic_vars {
        out.vars[var.id.0 as usize] = var.clone();
    }
    out
}

fn eval(model: &Model, params: &[(&str, f64)]) -> Outcome {
    let mut env = ParamEnv::default()
        .with_real("x", 0.0)
        .with_real("a", 0.0)
        .with_real("b", 0.0)
        .with_real("p", 0.5);
    for &(name, value) in params {
        env = env.with_real(name, value);
    }
    RefInterpreter::new(model).eval_log_density(&DataEnv::default(), &env)
}

#[track_caller]
fn finite(outcome: &Outcome) -> f64 {
    match outcome {
        Outcome::Finite(v) => *v,
        other => panic!("expected a finite value, got {other:?}"),
    }
}

#[track_caller]
fn assert_close(got: f64, want: f64, context: &str) {
    assert!(
        (got - want).abs() <= 1e-14 * want.abs(),
        "{context}: got {got:e}, want {want:e}"
    );
}

struct Case {
    rule: FpRewriteRule,
    /// Every accepted spelling of the left-hand side.
    forms: &'static [&'static str],
    /// Points where the original is accurate.
    moderate: &'static [&'static [(&'static str, f64)]],
    /// Points where it is not, with the true value.
    extreme: &'static [(&'static [(&'static str, f64)], f64)],
}

const LINE: &[&[(&str, f64)]] = &[&[("x", -2.0)], &[("x", 0.3)], &[("x", 3.0)]];
const PAIRS: &[&[(&str, f64)]] = &[
    &[("a", 1.5), ("b", -0.5), ("p", 0.3)],
    &[("a", 2.0), ("b", 1.0), ("p", 0.8)],
];
/// `ln(1 + e^-40)`, which rounds to `e^-40`.
const E_M40: f64 = 4.248_354_255_291_589e-18;

const CASES: [Case; 10] = [
    Case {
        rule: FpRewriteRule::LogOneAdd,
        forms: &["log(1 + x)", "log(x + 1)", "log(1.0 + x)"],
        moderate: &[&[("x", -0.5)], &[("x", 0.3)], &[("x", 3.0)]],
        extreme: &[(&[("x", 1e-16)], 1e-16), (&[("x", -1e-17)], -1e-17)],
    },
    Case {
        rule: FpRewriteRule::ExpSubOne,
        forms: &["exp(x) - 1", "exp(x) + -1", "-1 + exp(x)", "exp(x) - 1.0"],
        moderate: LINE,
        extreme: &[(&[("x", 1e-16)], 1e-16), (&[("x", -1e-17)], -1e-17)],
    },
    Case {
        rule: FpRewriteRule::LogOneAddExp,
        forms: &["log(1 + exp(x))", "log(exp(x) + 1)", "log1p(exp(x))"],
        moderate: LINE,
        extreme: &[(&[("x", 1000.0)], 1000.0)],
    },
    Case {
        rule: FpRewriteRule::LogSigmoid,
        forms: &["log(sigmoid(x))"],
        moderate: LINE,
        extreme: &[(&[("x", -1000.0)], -1000.0), (&[("x", 40.0)], -E_M40)],
    },
    Case {
        rule: FpRewriteRule::LogOneSubSigmoid,
        forms: &["log(1 - sigmoid(x))", "log1p(-sigmoid(x))"],
        moderate: LINE,
        extreme: &[(&[("x", 1000.0)], -1000.0), (&[("x", 40.0)], -40.0)],
    },
    Case {
        rule: FpRewriteRule::LogAddExpSelect,
        forms: &["log(exp(a) + exp(b))", "log(exp(b) + exp(a))"],
        moderate: PAIRS,
        extreme: &[
            (&[("a", 1000.0), ("b", 1000.0)], 1000.0 + LN_2),
            (&[("a", 1000.0), ("b", -1000.0)], 1000.0),
            (&[("a", -1000.0), ("b", 1000.0)], 1000.0),
            (&[("a", -1000.0), ("b", -1000.0)], -1000.0 + LN_2),
        ],
    },
    Case {
        rule: FpRewriteRule::LogDiffExp,
        forms: &["log(exp(a) - exp(b))"],
        moderate: PAIRS,
        extreme: &[
            (&[("a", 1000.0), ("b", 999.0)], 999.541_324_854_612_9),
            (&[("a", 1000.0), ("b", -1000.0)], 1000.0),
            (&[("a", -999.0), ("b", -1000.0)], -999.458_675_145_387_1),
        ],
    },
    // The reference interpreter evaluates `logit` as it is written here, so there is no point at
    // which the two differ.
    Case {
        rule: FpRewriteRule::LogDivOneSub,
        forms: &["log(p / (1 - p))"],
        moderate: &[&[("p", 1e-300)], &[("p", 0.3)], &[("p", 0.999)]],
        extreme: &[],
    },
    Case {
        rule: FpRewriteRule::CloglogInv,
        forms: &["1 - exp(-exp(x))"],
        moderate: LINE,
        extreme: &[(&[("x", -40.0)], E_M40), (&[("x", 1000.0)], 1.0)],
    },
    Case {
        rule: FpRewriteRule::LogMix,
        forms: &[
            "log(p * exp(a) + (1 - p) * exp(b))",
            "log(exp(a) * p + exp(b) * (1 - p))",
            "log((1 - p) * exp(b) + p * exp(a))",
            "log(exp(b) * (1 - p) + exp(a) * p)",
        ],
        moderate: PAIRS,
        extreme: &[
            (&[("a", 1000.0), ("b", 1000.0), ("p", 0.25)], 1000.0),
            (&[("a", -1000.0), ("b", -1000.0), ("p", 0.25)], -1000.0),
            (&[("a", 1000.0), ("b", 0.0), ("p", 0.5)], 1000.0 - LN_2),
        ],
    },
];

#[test]
fn every_rule_fires_and_repairs_the_value() {
    for rule in FpRewriteRule::ALL {
        assert!(CASES.iter().any(|c| c.rule == rule), "{rule:?} untested");
    }
    for case in &CASES {
        for form in case.forms {
            let model = expression(form);
            let out = stabilize(&model);
            assert_eq!(out.sites_rewritten, 1, "{form}");
            let CertWitness::FpStabilize(witness) = &out.certificate.witness else {
                panic!("wrong witness for {form}");
            };
            assert_eq!(witness.sites[0].rule, case.rule, "{form}");
            assert_eq!(
                out.rewrite.evidence,
                Evidence::Proved {
                    theorem: THEOREM_FP_STABILIZE.to_owned(),
                    witness_hash: out.certificate.digest,
                }
            );
            assert_eq!(out.rewrite.reconstruct.kind, KernelKind::Identity);
            assert_eq!(out.rewrite.explain.pass, 1);
            assert_eq!(out.rewrite.explain.status, DecisionStatus::Fired);

            let stable = with_density(&model, &out.rewrite.post);
            for at in case.moderate {
                let before = finite(&eval(&model, at));
                assert_close(
                    finite(&eval(&stable, at)),
                    before,
                    &format!("{form} {at:?}"),
                );
            }
            for (at, want) in case.extreme {
                if let Outcome::Finite(before) = eval(&model, at) {
                    assert!(
                        (before - want).abs() > 1e-3 * want.abs(),
                        "{form} is accurate at {at:?} already"
                    );
                }
                assert_close(finite(&eval(&stable, at)), *want, &format!("{form} {at:?}"));
            }
            assert!(
                stabilize_fp_expressions(&out.rewrite.post)
                    .expect("certified")
                    .is_none(),
                "{form} is not stable after one call"
            );
        }
    }
}

#[test]
fn nested_patterns_compose() {
    let model = expression("log(1 + exp(log(1 + x)))");
    let out = stabilize(&model);
    assert_eq!(out.sites_rewritten, 2);
    let stable = with_density(&model, &out.rewrite.post);
    for x in [-0.5_f64, 1e-16, 1.0, 1e300] {
        let want = x.ln_1p().exp().ln_1p();
        assert_close(finite(&eval(&stable, &[("x", x)])), want, "nested");
    }

    let model = expression("2 * (log(sigmoid(x)) + log(1 - sigmoid(x)))");
    let out = stabilize(&model);
    assert_eq!(out.sites_rewritten, 2);
    let stable = with_density(&model, &out.rewrite.post);
    for (x, want) in [(1000.0, -2000.0), (-1000.0, -2000.0), (40.0, -80.0)] {
        assert!(!matches!(eval(&model, &[("x", x)]), Outcome::Finite(_)));
        assert_close(finite(&eval(&stable, &[("x", x)])), want, "sum");
    }
    let at = [("x", 0.7)];
    let want = finite(&eval(&model, &at));
    assert_close(finite(&eval(&stable, &at)), want, "sum");

    // Operands that are used more than once, and that are rewritten themselves.
    let model = expression("log(exp(log(1 + x)) + exp(exp(a) - 1))");
    let out = stabilize(&model);
    assert_eq!(out.sites_rewritten, 3);
    let stable = with_density(&model, &out.rewrite.post);
    let at = [("x", 0.4), ("a", 1.1)];
    let want = finite(&eval(&model, &at));
    assert_close(finite(&eval(&stable, &at)), want, "log_add_exp");
}

#[test]
fn a_replacement_can_expose_another_pattern() {
    let model = expression("log(1 + -sigmoid(x))");
    let first = stabilize(&model);
    let middle = with_density(&model, &first.rewrite.post);
    let second = stabilize_fp_expressions(&first.rewrite.post)
        .expect("certified")
        .expect("log1p(-sigmoid(x))");
    let stable = with_density(&middle, &second.rewrite.post);
    assert_close(finite(&eval(&stable, &[("x", 1000.0)])), -1000.0, "second");
    assert!(
        stabilize_fp_expressions(&second.rewrite.post)
            .expect("certified")
            .is_none()
    );
}

#[test]
fn stable_models_are_left_alone() {
    for expr in [
        "x * a + b",
        "log(2 + x)",
        "log(1 - x)",
        "exp(x) - 2",
        "exp(x) + 1",
        "1 - exp(x)",
        "1 - exp(exp(x))",
        "log(sigmoid(x) + a)",
        "log(p / (1 - a))",
        "log(p * exp(a) + (1 - x) * exp(b))",
        "log1p(x) + log1p_exp(a)",
    ] {
        let pre = expression(expr).to_constrained_density();
        assert!(
            stabilize_fp_expressions(&pre).expect("ok").is_none(),
            "{expr}"
        );
    }
}

/// `log(w exp(a) + (1 - w) exp(b))` can be finite for `w > 1`, where `log_mix` is undefined.
#[test]
fn log_mix_needs_a_probability() {
    let form = |w: &str| format!("log({w} * exp(a) + (1 - {w}) * exp(b))");
    let fires = |model: &Model| {
        stabilize_fp_expressions(&model.to_constrained_density())
            .expect("ok")
            .is_some()
    };
    for w in ["x", "2", "0", "1", "exp(x)"] {
        assert!(!fires(&expression(&form(w))), "{w}");
    }
    for w in ["p", "0.25", "sigmoid(x)"] {
        assert!(fires(&expression(&form(w))), "{w}");
    }
    for (definition, expected) in [("sigmoid(x)", true), ("exp(x)", false)] {
        let body = format!("w = {definition}\n    potential(x, a, b) += {}", form("w"));
        assert_eq!(fires(&potential(&body)), expected, "{definition}");
    }

    let model = expression(&form("x"));
    let outcome = eval(&model, &[("x", 2.0), ("a", 0.0), ("b", -1.0)]);
    assert_close(finite(&outcome), (2.0 - (-1.0_f64).exp()).ln(), "w = 2");

    // The checker refuses it as well.
    let pre = model.to_constrained_density();
    let (old_expr, operands) = {
        let FactorKind::Potential { expr, .. } = &pre.factors[0].kind else {
            unreachable!("potential");
        };
        let find = |name: &str| {
            let id = model.var_by_name(name).expect("var").id;
            let is_ref = |n: &numenomics_model::ExprNode| matches!(n.kind, ExprKind::Atom { atom: Atom::Ref(v), .. } if v == id);
            let at = pre.exprs.nodes().iter().position(is_ref).expect("ref");
            ExprId(u32::try_from(at).expect("id"))
        };
        (*expr, vec![find("x"), find("a"), find("b")])
    };
    let mut post = pre.clone();
    let new_expr = push_map(&mut post, MapOp::LogMix, operands);
    set_potential(&mut post, 0, new_expr);
    let sites = vec![FpRewriteSite {
        old_expr,
        new_expr,
        rule: FpRewriteRule::LogMix,
    }];
    assert!(matches!(
        verify_certificate(&pre, &post, &seal(&pre, &post, sites)),
        Err(CertError::InvalidFpStabilize(_))
    ));
}

/// Dropping a filled tensor of ones would drop its dimensions.
#[test]
fn a_filled_tensor_is_not_the_constant_one() {
    let mut model = expression("log(1 + x)");
    let one = model
        .exprs
        .nodes()
        .iter()
        .find_map(|n| match &n.kind {
            ExprKind::Map {
                op: MapOp::Add,
                args,
            } => Some(args[0]),
            _ => None,
        })
        .expect("1 + x");
    let mut exprs = numenomics_model::ExprStore::new();
    for (i, node) in model.exprs.nodes().iter().enumerate() {
        let kind = if i == one.0 as usize {
            ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Real(1.0),
                },
                dims: vec![DimId(0)],
            }
        } else {
            node.kind.clone()
        };
        exprs.push(kind, node.span);
    }
    model.exprs = exprs;
    let pre = model.to_constrained_density();
    assert!(stabilize_fp_expressions(&pre).expect("ok").is_none());
}

const REGRESSION: &str = r"
model regression[Group, Obs](g: index[Group][Obs], y: real[Obs], z: real[Obs], w: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    raw ~ normal(0, 1)
    scale = log(1 + exp(raw))
    plate j in Group {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[g[i]], 1)
        observe z[i] ~ normal(exp(raw * w[i]) - 1, scale) | weight(log(1 + exp(w[i])))
    }
}
";

/// Arguments, modifiers, plates, and deterministic variables are rewritten; the rest is kept, and
/// later passes still apply.
#[test]
fn rewrites_every_part_of_a_factor() {
    let model = compile(REGRESSION);
    let pre = model.to_constrained_density();
    let out = stabilize(&model);
    assert_eq!(out.sites_rewritten, 3);
    let post = &out.rewrite.post;
    assert_eq!(post.state_vars, pre.state_vars);
    assert_eq!(
        &post.exprs.nodes()[..pre.exprs.len()],
        pre.exprs.nodes(),
        "the arena is only extended"
    );
    let changed: Vec<bool> = pre
        .factors
        .iter()
        .zip(&post.factors)
        .map(|(a, b)| a != b)
        .collect();
    assert_eq!(changed.iter().filter(|&&c| c).count(), 1);
    assert_ne!(
        pre.deterministic_vars[0].init,
        post.deterministic_vars[0].init
    );

    let data = DataEnv::default()
        .with_dim("Group", 2)
        .with_dim("Obs", 3)
        .with_indices("g", &[0, 1, 1])
        .with_reals("y", vec![0.3, -1.0, 2.0])
        .with_reals("z", vec![0.1, 0.5, -0.4])
        .with_reals("w", vec![0.2, -0.6, 1.1]);
    let params = ParamEnv::default()
        .with_real("mu", 0.4)
        .with_real("tau", 1.3)
        .with_real("raw", 0.8)
        .with_reals("alpha", vec![0.1, 0.9]);
    let before = RefInterpreter::new(&model).eval_log_density(&data, &params);
    let stable = with_density(&model, post);
    let after = RefInterpreter::new(&stable).eval_log_density(&data, &params);
    assert_close(finite(&after), finite(&before), "regression");

    let elim = eliminate_block_diag_logquad(post)
        .expect("certified")
        .expect("alpha is still eliminated");
    verify_certificate(post, &elim.rewrite.post, &elim.certificate).expect("chain");
}

#[test]
fn the_pass_is_deterministic() {
    let pre = compile(REGRESSION).to_constrained_density();
    let run = || {
        stabilize_fp_expressions(&pre)
            .expect("certified")
            .expect("fires")
    };
    let (a, b) = (run(), run());
    assert_eq!(a.certificate, b.certificate);
    assert_eq!(a.rewrite.post, b.rewrite.post);
}

// ---------------------------------------------------------------------------
// Tampering
// ---------------------------------------------------------------------------

fn seal(
    pre: &Density<Constrained>,
    post: &Density<Constrained>,
    sites: Vec<FpRewriteSite>,
) -> RewriteCertificate {
    RewriteCertificate::seal(
        RULE_FP_STABILIZE,
        THEOREM_FP_STABILIZE,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::FpStabilize(FpStabilizeWitness { sites }),
    )
}

fn push_map(d: &mut Density<Constrained>, op: MapOp, args: Vec<ExprId>) -> ExprId {
    d.exprs
        .push(ExprKind::Map { op, args }, SourceSpan::default())
}

fn set_potential(d: &mut Density<Constrained>, factor: usize, new: ExprId) {
    let FactorKind::Potential { expr, .. } = &mut d.factors[factor].kind else {
        panic!("not a potential");
    };
    *expr = new;
}

/// Rebuilds the arena with the node `at` replaced.
fn replace_node(d: &mut Density<Constrained>, at: ExprId, kind: &ExprKind) {
    let nodes = d.exprs.nodes().to_vec();
    d.exprs = numenomics_model::ExprStore::new();
    for (i, node) in nodes.into_iter().enumerate() {
        let kind = if i == at.0 as usize {
            kind.clone()
        } else {
            node.kind
        };
        d.exprs.push(kind, node.span);
    }
}

struct Rewritten {
    pre: Density<Constrained>,
    post: Density<Constrained>,
    sites: Vec<FpRewriteSite>,
}

fn rewritten(model: &Model) -> Rewritten {
    let out = stabilize(model);
    let CertWitness::FpStabilize(witness) = out.certificate.witness else {
        panic!("wrong witness");
    };
    Rewritten {
        pre: model.to_constrained_density(),
        post: out.rewrite.post,
        sites: witness.sites,
    }
}

impl Rewritten {
    /// Applies `tamper`, seals the result anew so that every hash is right, and replays it.
    fn replay(
        &self,
        tamper: impl FnOnce(&mut Density<Constrained>, &mut Vec<FpRewriteSite>),
    ) -> Result<(), CertError> {
        let mut post = self.post.clone();
        let mut sites = self.sites.clone();
        tamper(&mut post, &mut sites);
        verify_certificate(&self.pre, &post, &seal(&self.pre, &post, sites))
    }
}

#[test]
fn rejects_tampered_witnesses() {
    // Sites: log1p(x) first, then log1p_exp of it.
    let r = rewritten(&expression("log(1 + exp(log(1 + x)))"));
    r.replay(|_, _| {}).expect("untampered");

    // Every rule but the right one.
    for site in 0..2 {
        for rule in FpRewriteRule::ALL {
            if rule != r.sites[site].rule {
                let result = r.replay(|_, sites| sites[site].rule = rule);
                assert!(
                    matches!(result, Err(CertError::InvalidFpStabilize(_))),
                    "{rule:?} at {site}: {result:?}"
                );
            }
        }
    }
    let invalid = |result: Result<(), CertError>| {
        assert!(
            matches!(result, Err(CertError::InvalidFpStabilize(_))),
            "{result:?}"
        );
    };
    // A missing, repeated, misplaced, or dangling site.
    invalid(r.replay(|_, sites| *sites = vec![sites[1]]));
    invalid(r.replay(|_, sites| sites.truncate(1)));
    invalid(r.replay(|_, sites| sites.push(sites[0])));
    invalid(r.replay(|_, sites| {
        let new = sites[0].new_expr;
        sites[0].new_expr = sites[1].new_expr;
        sites[1].new_expr = new;
    }));
    invalid(r.replay(|_, sites| sites[0].old_expr = sites[1].old_expr));
    invalid(r.replay(|_, sites| sites[1].new_expr = ExprId(9999)));
    invalid(r.replay(|_, sites| sites[1].new_expr = sites[1].old_expr));
}

#[test]
fn rejects_vacuous_rewrites() {
    let r = rewritten(&expression("log(1 + x)"));
    let vacuous = |result: Result<(), CertError>| {
        assert!(
            matches!(result, Err(CertError::VacuousRewrite(_))),
            "{result:?}"
        );
    };
    vacuous(r.replay(|_, sites| sites.clear()));
    // No change at all.
    vacuous(r.replay(|post, _| *post = r.pre.clone()));
    // A second site at a node that the first one consumes, so that no factor refers to it.
    vacuous(r.replay(|_, sites| {
        sites.push(FpRewriteSite {
            old_expr: ExprId(sites[0].old_expr.0 - 1),
            ..sites[0]
        });
    }));
    // The new node is there, but the factor still has the old one.
    let unused = r.replay(|post, _| post.factors.clone_from(&r.pre.factors));
    assert!(
        matches!(unused, Err(CertError::InvalidFpStabilize(_))),
        "{unused:?}"
    );
}

#[test]
fn rejects_an_altered_arena() {
    let r = rewritten(&expression("log(exp(a) + exp(b)) + log(1 + x)"));
    let select = r
        .sites
        .iter()
        .find(|s| s.rule == FpRewriteRule::LogAddExpSelect)
        .expect("site")
        .new_expr;
    let map = |e: ExprId| match &r.post.exprs.get(e).expect("node").kind {
        ExprKind::Map { op, args } => (*op, args.clone()),
        other => panic!("{other:?}"),
    };
    let with = |at: ExprId, op: MapOp, args: Vec<ExprId>| {
        let result = r.replay(|post, _| replace_node(post, at, &ExprKind::Map { op, args }));
        assert!(
            matches!(result, Err(CertError::InvalidFpStabilize(_))),
            "{at:?} {op:?}: {result:?}"
        );
    };
    let (_, branches) = map(select);
    let (_, compared) = map(branches[0]);
    let (_, above) = map(branches[1]);
    let (_, shifted) = map(above[1]);
    let (_, difference) = map(shifted[0]);
    // Swapped branches, a weaker comparison, the wrong base, softplus as log1p, a flipped sign.
    with(
        select,
        MapOp::Select,
        vec![branches[0], branches[2], branches[1]],
    );
    with(branches[0], MapOp::Lt, compared.clone());
    with(branches[1], MapOp::Add, vec![compared[1], above[1]]);
    with(above[1], MapOp::Log1p, shifted.clone());
    with(shifted[0], MapOp::Sub, vec![difference[1], difference[0]]);
    // The copied parent of the two sites.
    let FactorKind::Potential { expr: root, .. } = r.post.factors[0].kind else {
        panic!("not a potential");
    };
    let (op, args) = map(root);
    assert_eq!(op, MapOp::Add);
    with(root, MapOp::Sub, args.clone());
    with(root, MapOp::Add, vec![args[1], args[0]]);
    with(root, MapOp::Add, vec![args[0], args[0]]);

    // An existing node.
    let result = r.replay(|post, _| {
        replace_node(
            post,
            ExprId(0),
            &ExprKind::Atom {
                atom: Atom::Const(Literal::Real(7.0)),
                dims: Vec::new(),
            },
        );
    });
    assert!(matches!(result, Err(CertError::InvalidPostFactors(_))));
}

#[test]
fn rejects_an_altered_density() {
    let r = rewritten(&compile(REGRESSION));
    r.replay(|_, _| {}).expect("untampered");
    let observed = r
        .post
        .factors
        .iter()
        .zip(&r.pre.factors)
        .position(|(new, old)| new != old)
        .expect("rewritten factor");

    let factors = |result: Result<(), CertError>| {
        assert!(
            matches!(result, Err(CertError::InvalidPostFactors(_))),
            "{result:?}"
        );
    };
    factors(r.replay(|post, _| drop(post.factors.pop())));
    factors(r.replay(|post, _| post.factors.push(post.factors[0].clone())));
    factors(r.replay(|post, _| post.factors.swap(0, 1)));
    factors(r.replay(|post, _| post.factors[observed].modifier = None));
    factors(r.replay(|post, _| post.factors[observed].plates.clear()));
    factors(r.replay(|post, _| post.factors[0].id.0 += 100));
    factors(r.replay(|post, _| {
        if let FactorKind::Dist { role, .. } = &mut post.factors[observed].kind {
            *role = FactorRole::Latent;
        }
    }));

    let invalid = |result: Result<(), CertError>| {
        assert!(
            matches!(result, Err(CertError::InvalidFpStabilize(_))),
            "{result:?}"
        );
    };
    // An untouched factor whose argument changes, and arguments in the wrong order.
    invalid(r.replay(|post, _| {
        if let FactorKind::Dist { args, .. } = &mut post.factors[0].kind {
            args[0] = args[1];
        }
    }));
    invalid(r.replay(|post, _| {
        if let FactorKind::Dist { args, .. } = &mut post.factors[observed].kind {
            args.swap(0, 1);
        }
    }));
    invalid(r.replay(|post, _| {
        post.deterministic_vars
            .clone_from(&r.pre.deterministic_vars);
    }));
    invalid(r.replay(|post, _| post.deterministic_vars[0].init = None));
    invalid(r.replay(|post, _| post.deterministic_vars[0].name.push('_')));
    invalid(r.replay(|post, _| post.deterministic_vars.clear()));
    invalid(r.replay(|post, _| drop(post.data_vars.pop())));
    invalid(r.replay(|post, _| drop(post.dims.pop())));
    assert_eq!(
        r.replay(|post, _| drop(post.state_vars.pop())),
        Err(CertError::SurvivingStateMismatch)
    );
}

#[test]
fn rejects_a_certificate_for_something_else() {
    let model = expression("log(1 + x)");
    let pre = model.to_constrained_density();
    let out = stabilize(&model);
    let post = &out.rewrite.post;

    // Not sealed again: the digest no longer covers the payload.
    let mut cert = out.certificate.clone();
    let CertWitness::FpStabilize(witness) = &mut cert.witness else {
        panic!("wrong witness");
    };
    witness.sites[0].rule = FpRewriteRule::ExpSubOne;
    assert_eq!(
        verify_certificate(&pre, post, &cert),
        Err(CertError::DigestMismatch)
    );

    let cert = RewriteCertificate::seal(
        RULE_FP_STABILIZE,
        THEOREM_NON_CENTER,
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        out.certificate.witness,
    );
    assert!(matches!(
        verify_certificate(&pre, post, &cert),
        Err(CertError::UnknownTheorem { .. })
    ));
}

// ---------------------------------------------------------------------------
// Astra Wave 2B review regressions (Findings 2–6)
// ---------------------------------------------------------------------------

#[test]
fn refuses_misaligned_tensor_log_add_exp_and_repeated_axis_log_mix() {
    // Finding 2a: a[I, J] and b[J, I] have opposite axis orders, so Pass 0 rejects the
    // transposed broadcast up front AND `stabilize_fp_expressions` still refuses unchecked IR.
    let misaligned_src = r"
model misaligned[I, J](a: real[I, J], b: real[J, I]) {
    x ~ normal(0, 1)
    potential(x) += sum(log(exp(a) + exp(b)))
}
";
    assert!(
        compile_source(misaligned_src, &ModuleRegistry::new(), None).is_err(),
        "Pass 0 must reject transposed tensor axes [I, J] vs [J, I]"
    );

    // Same axis order [I, J] vs [I, J] IS safe and fires cleanly.
    let aligned = compile(
        r"
model aligned[I, J](a: real[I, J], b: real[I, J]) {
    x ~ normal(0, 1)
    potential(x) += sum(log(exp(a) + exp(b)))
}
",
    );
    assert!(
        stabilize_fp_expressions(&aligned.to_constrained_density())
            .expect("certified")
            .is_some(),
        "LogAddExpSelect should still fire on identically aligned tensors [I, J]"
    );

    // Defense-in-depth: even if Pass 0 is bypassed with transposed dims `[J, I]` on `b`,
    // `stabilize_fp_expressions` refuses to fire `LogAddExpSelect`.
    let mut unchecked_misaligned = aligned;
    let b_var = unchecked_misaligned
        .vars
        .iter_mut()
        .find(|v| v.name == "b")
        .expect("b");
    b_var.ty.dims.reverse();
    assert!(
        stabilize_fp_expressions(&unchecked_misaligned.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogAddExpSelect must refuse misaligned tensor axes [I, J] vs [J, I]"
    );

    // Finding 2b: repeated axes [N, N] with scalar p mishandles axis mapping in RefInterpreter.
    let repeated = compile(
        r"
model repeated[N](a: real[N, N], b: real[N, N]) {
    p: interval(0, 1) ~ beta(2, 2)
    potential(p) += sum(log(p * exp(a) + (1 - p) * exp(b)))
}
",
    );
    assert!(
        stabilize_fp_expressions(&repeated.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogMix must refuse repeated tensor axes [N, N]"
    );
}

#[test]
fn log_mix_refuses_unchecked_data_interval_variable() {
    // Finding 3: `data_vars` support is not enforced at runtime, so `p = 2` is finite on LHS
    // and OutsideSupport on RHS. Must NOT fire on data-declared `interval(0, 1)`.
    let data_p = compile(
        r"
model data_mix(p: interval(0, 1)) {
    a ~ normal(0, 1)
    b ~ normal(0, 1)
    potential(a, b) += log(p * exp(a) + (1 - p) * exp(b))
}
",
    );
    assert!(
        stabilize_fp_expressions(&data_p.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogMix must not trust unchecked data variable interval support"
    );
}

#[test]
fn rejects_signed_zero_literal_tampering() {
    // Finding 4: flipping +0.0 to -0.0 in an unrelated pre-existing literal must be rejected.
    let model = expression("select(x == 0.0, 1.0, 2.0) + log(1 + x)");
    let r = rewritten(&model);
    let zero_idx = r
        .pre
        .exprs
        .nodes()
        .iter()
        .position(|n| {
            matches!(
                n.kind,
                ExprKind::Atom {
                    atom: Atom::Const(Literal::Real(v)),
                    ..
                } if v.to_bits() == 0.0_f64.to_bits()
            )
        })
        .expect("must find +0.0 literal");
    let zero_id = ExprId(u32::try_from(zero_idx).expect("id"));
    let result = r.replay(|post, _| {
        replace_node(
            post,
            zero_id,
            &ExprKind::Atom {
                atom: Atom::Const(Literal::Real(-0.0)),
                dims: Vec::new(),
            },
        );
    });
    assert!(
        matches!(result, Err(CertError::InvalidPostFactors(_))),
        "flipping +0.0 to -0.0 must be rejected, got {result:?}"
    );
}

#[test]
fn refuses_integer_operands_that_could_overflow_sub_or_neg() {
    // Finding 5: `LogAddExpSelect` inserts `Sub` and `LogSigmoid` inserts `Neg`, which overflow
    // on integer `i64::MIN` / `a = 1`. Must refuse integer operands.
    let int_lse = compile(
        r"
model int_lse(ia: int, ib: int) {
    x ~ normal(0, 1)
    potential(x) += log(exp(ia) + exp(ib))
}
",
    );
    assert!(
        stabilize_fp_expressions(&int_lse.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogAddExpSelect must refuse integer operands"
    );

    let int_sig = compile(
        r"
model int_sig(ix: int) {
    x ~ normal(0, 1)
    potential(x) += log(sigmoid(ix))
}
",
    );
    assert!(
        stabilize_fp_expressions(&int_sig.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogSigmoid must refuse integer operands"
    );
}

#[test]
fn rejects_cyclic_or_forward_referencing_post_arena_suffix() {
    // Finding 6: unreachable cyclic/forward-referencing suffix node must be rejected.
    let r = rewritten(&expression("log(1 + x)"));
    let result = r.replay(|post, _| {
        let bad_id = ExprId(u32::try_from(post.exprs.len()).expect("id"));
        // Self-referencing unreachable suffix node (`bad_id` references `bad_id`).
        post.exprs.push(
            ExprKind::Map {
                op: MapOp::Neg,
                args: vec![bad_id],
            },
            SourceSpan::default(),
        );
    });
    assert!(
        matches!(result, Err(CertError::InvalidPostFactors(_))),
        "self-referencing suffix node must be rejected, got {result:?}"
    );
}

// ---------------------------------------------------------------------------
// Astra Wave 2B re-check regressions (P1 Findings 1–4)
// ---------------------------------------------------------------------------

#[test]
fn refuses_broadcast_transposed_and_unary_repeated_axis_layouts() {
    // Re-check Finding 1a: `v[J] + a[I, J]` broadcasts to `[I, J]`, which does NOT match `b[J, I]`.
    // Pass 0 now rejects this up front; also verify defense-in-depth on unchecked IR.
    let broadcast_transposed_src = r"
model broadcast_transposed[I, J](v: real[J], a: real[I, J], b: real[J, I]) {
    x ~ normal(0, 1)
    potential(x) += sum(log(exp(v + a) + exp(b)))
}
";
    assert!(
        compile_source(broadcast_transposed_src, &ModuleRegistry::new(), None).is_err(),
        "Pass 0 must reject transposed v[J] + a[I, J] combined with b[J, I]"
    );
    let mut broadcast_transposed = compile(
        r"
model broadcast_transposed[I, J](v: real[J], a: real[I, J], b: real[I, J]) {
    x ~ normal(0, 1)
    potential(x) += sum(log(exp(v + a) + exp(b)))
}
",
    );
    broadcast_transposed
        .vars
        .iter_mut()
        .find(|v| v.name == "b")
        .expect("b")
        .ty
        .dims
        .reverse();
    assert!(
        stabilize_fp_expressions(&broadcast_transposed.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogAddExpSelect must infer [I, J] for v[J] + a[I, J] and refuse mismatch with b[J, I]"
    );

    // Re-check Finding 1b: unary `-a` must preserve repeated axes `[N, N]` (never deduplicate
    // to `[N]`), so `LogMix` refuses `p * exp(-a) + (1 - p) * exp(-b)`.
    let unary_repeated = compile(
        r"
model unary_repeated[N](a: real[N, N], b: real[N, N]) {
    p: interval(0, 1) ~ beta(2, 2)
    potential(p) += sum(log(p * exp(-a) + (1 - p) * exp(-b)))
}
",
    );
    assert!(
        stabilize_fp_expressions(&unary_repeated.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogMix must preserve [N, N] through unary Neg and refuse repeated axes"
    );

    // Re-check Finding 1c: scalar-condition `select(c, a[I, J], b[J, I])` is rejected by Pass 0
    // AND refused by `stabilize_fp_expressions` on unchecked IR.
    let select_dynamic_src = r"
model select_dynamic[I, J](c: bool, a: real[I, J], b: real[J, I]) {
    x ~ normal(0, 1)
    potential(x) += sum(log(exp(select(c, a, b)) + exp(a)))
}
";
    assert!(
        compile_source(select_dynamic_src, &ModuleRegistry::new(), None).is_err(),
        "Pass 0 must reject transposed select branches [I, J] vs [J, I]"
    );
    let mut select_dynamic = compile(
        r"
model select_dynamic[I, J](c: bool, a: real[I, J], b: real[I, J]) {
    x ~ normal(0, 1)
    potential(x) += sum(log(exp(select(c, a, b)) + exp(a)))
}
",
    );
    select_dynamic
        .vars
        .iter_mut()
        .find(|v| v.name == "b")
        .expect("b")
        .ty
        .dims
        .reverse();
    assert!(
        stabilize_fp_expressions(&select_dynamic.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogAddExpSelect must refuse dynamic-layout Select operand"
    );
}

#[test]
fn refuses_misaligned_gather_and_partial_reduce_layouts() {
    // Re-check Finding 1d: `Gather` removes the `axis`-th occurrence of `dim`, NOT absolute
    // axis `0`. On `a[I, J]`, gathering `dim = J, axis = 0` with scalar `idx_j: index[J]` yields
    // `[I]`, NOT `[J]`. Comparing against `b[J]` must NOT fire `LogAddExpSelect`.
    let mut gather_model = compile(
        r"
model gather_occ[I, J](a: real[I, J], b: real[J], idx_j: index[J]) {
    x ~ normal(0, 1)
    potential(x) += sum(log(exp(b) + exp(b)))
}
",
    );
    let src_var = gather_model.var_by_name("a").expect("a").id;
    let rhs_var = gather_model.var_by_name("b").expect("b").id;
    let idx_var = gather_model.var_by_name("idx_j").expect("idx_j").id;
    let dim_j = gather_model
        .dims
        .iter()
        .find(|d| d.name == "J")
        .expect("J")
        .id;
    let src_ref = gather_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(src_var),
            dims: Vec::new(),
        },
        SourceSpan::default(),
    );
    let idx_ref = gather_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(idx_var),
            dims: Vec::new(),
        },
        SourceSpan::default(),
    );
    let gathered = gather_model.exprs.push(
        ExprKind::Gather {
            source: src_ref,
            dim: dim_j,
            axis: 0,
            index: idx_ref,
        },
        SourceSpan::default(),
    );
    let rhs_ref = gather_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(rhs_var),
            dims: Vec::new(),
        },
        SourceSpan::default(),
    );
    let exp_lhs = gather_model.exprs.push(
        ExprKind::Map {
            op: MapOp::Exp,
            args: vec![gathered],
        },
        SourceSpan::default(),
    );
    let exp_rhs = gather_model.exprs.push(
        ExprKind::Map {
            op: MapOp::Exp,
            args: vec![rhs_ref],
        },
        SourceSpan::default(),
    );
    let sum_exp = gather_model.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![exp_lhs, exp_rhs],
        },
        SourceSpan::default(),
    );
    let log_sum = gather_model.exprs.push(
        ExprKind::Map {
            op: MapOp::Log,
            args: vec![sum_exp],
        },
        SourceSpan::default(),
    );
    let pot_idx = gather_model
        .factors
        .iter()
        .position(|f| matches!(f.kind, FactorKind::Potential { .. }))
        .expect("potential");
    gather_model.factors[pot_idx].kind = FactorKind::Potential {
        expr: log_sum,
        scope: Vec::new(),
        role: numenomics_model::PotentialRole::Raw,
    };
    assert!(
        stabilize_fp_expressions(&gather_model.to_constrained_density())
            .expect("ok")
            .is_none(),
        "Gather(a[I, J], dim=J, axis=0, idx_j) has dims [I] != b[J] and must NOT fire"
    );
}

#[test]
fn refuses_partial_reduce_repeated_axis_layout() {
    // Re-check Finding 1e: `Reduce` removes ONE occurrence per entry in `dims`, NOT all.
    // Reducing `[N]` once from `a[N, N]` yields `[N]` (NOT scalar `[]`), so pairing with `b[M]`
    // must NOT fire `LogAddExpSelect`.
    let mut reduce_model = compile(
        r"
model reduce_occ[N, M](a: real[N, N], b: real[M]) {
    x ~ normal(0, 1)
    potential(x) += sum(log(exp(b) + exp(b)))
}
",
    );
    let matrix_var = reduce_model.var_by_name("a").expect("a").id;
    let vector_var = reduce_model.var_by_name("b").expect("b").id;
    let dim_n = reduce_model
        .dims
        .iter()
        .find(|d| d.name == "N")
        .expect("N")
        .id;
    let matrix_ref = reduce_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(matrix_var),
            dims: Vec::new(),
        },
        SourceSpan::default(),
    );
    let reduced = reduce_model.exprs.push(
        ExprKind::Reduce {
            op: numenomics_model::ReduceOp::Sum,
            arg: matrix_ref,
            dims: vec![dim_n],
        },
        SourceSpan::default(),
    );
    let vector_ref = reduce_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(vector_var),
            dims: Vec::new(),
        },
        SourceSpan::default(),
    );
    let exp_reduced = reduce_model.exprs.push(
        ExprKind::Map {
            op: MapOp::Exp,
            args: vec![reduced],
        },
        SourceSpan::default(),
    );
    let exp_vector = reduce_model.exprs.push(
        ExprKind::Map {
            op: MapOp::Exp,
            args: vec![vector_ref],
        },
        SourceSpan::default(),
    );
    let combined = reduce_model.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![exp_reduced, exp_vector],
        },
        SourceSpan::default(),
    );
    let log_combined = reduce_model.exprs.push(
        ExprKind::Map {
            op: MapOp::Log,
            args: vec![combined],
        },
        SourceSpan::default(),
    );
    let pot_idx = reduce_model
        .factors
        .iter()
        .position(|f| matches!(f.kind, FactorKind::Potential { .. }))
        .expect("potential");
    reduce_model.factors[pot_idx].kind = FactorKind::Potential {
        expr: log_combined,
        scope: Vec::new(),
        role: numenomics_model::PotentialRole::Raw,
    };
    assert!(
        stabilize_fp_expressions(&reduce_model.to_constrained_density())
            .expect("ok")
            .is_none(),
        "Reduce(a[N, N], [N]) has dims [N] (not scalar []) != b[M] and must NOT fire"
    );
}

#[test]
fn refuses_deterministic_aliases_of_integer_or_mixed_select_operands() {
    // Re-check Finding 2a: deterministic `z: real = ix` still holds `Scalar::Int` at runtime.
    let det_int_lse = compile(
        r"
model det_int_lse(ix: int) {
    x ~ normal(0, 1)
    z: real = ix
    w: real = 1
    potential(x) += log(exp(z) + exp(w))
}
",
    );
    assert!(
        stabilize_fp_expressions(&det_int_lse.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogAddExpSelect must recursively inspect deterministic aliases of integer vars"
    );

    // Re-check Finding 2b: deterministic integer alias into `LogSigmoid`.
    let det_int_sig = compile(
        r"
model det_int_sig(ix: int) {
    x ~ normal(0, 1)
    z: real = ix
    potential(x) += log(sigmoid(z))
}
",
    );
    assert!(
        stabilize_fp_expressions(&det_int_sig.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogSigmoid must recursively inspect deterministic aliases of integer vars"
    );

    // Re-check Finding 2c: mixed-type `Select` deterministic alias.
    let det_mixed_select = compile(
        r"
model det_mixed_select(c: bool, ix: int) {
    x ~ normal(0, 1)
    z: real = select(c, 1.0, ix)
    w: real = 1.0
    potential(x) += log(exp(z) + exp(w))
}
",
    );
    assert!(
        stabilize_fp_expressions(&det_mixed_select.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogAddExpSelect must refuse mixed-type Select deterministic alias"
    );
}

#[test]
fn rejects_signed_zero_tampering_in_copied_ancestors_and_fill_atoms() {
    // Re-check Finding 3a: appending fresh `-0.0` and copied `x == -0.0` / `select` ancestors
    // in `select(x == 0.0, 1.0, 2.0) + log(1 + x)` must be rejected by bit-exact child zipping.
    let model = expression("select(x == 0.0, 1.0, 2.0) + log(1 + x)");
    let r = rewritten(&model);
    let result = r.replay(|post, _| {
        let FactorKind::Potential { expr: old_root, .. } = r.pre.factors[0].kind else {
            panic!("potential");
        };
        let FactorKind::Potential { expr: new_root, .. } = post.factors[0].kind else {
            panic!("potential");
        };
        let ExprKind::Map {
            op: MapOp::Add,
            args: root_args,
        } = post.exprs.get(new_root).expect("root").kind.clone()
        else {
            panic!("expected Add root");
        };
        let (old_select, new_log1p) = (root_args[0], root_args[1]);
        let ExprKind::Map {
            op: MapOp::Select,
            args: sel_args,
        } = r.pre.exprs.get(old_select).expect("select").kind.clone()
        else {
            panic!("expected Select");
        };
        let ExprKind::Map {
            op: MapOp::Eq,
            args: eq_args,
        } = r.pre.exprs.get(sel_args[0]).expect("eq").kind.clone()
        else {
            panic!("expected Eq");
        };
        assert_ne!(old_root, new_root);
        let neg_zero = post.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(-0.0)),
                dims: Vec::new(),
            },
            SourceSpan::default(),
        );
        let new_eq = push_map(post, MapOp::Eq, vec![eq_args[0], neg_zero]);
        let new_select = push_map(post, MapOp::Select, vec![new_eq, sel_args[1], sel_args[2]]);
        let forged_root = push_map(post, MapOp::Add, vec![new_select, new_log1p]);
        set_potential(post, 0, forged_root);
    });
    assert!(
        matches!(result, Err(CertError::InvalidFpStabilize(_))),
        "copied ancestor swapping +0.0 for -0.0 must be rejected, got {result:?}"
    );

    // Re-check Finding 3b: flipping `Atom::Fill` +0.0 to -0.0 in pre-existing arena must fail.
    let mut fill_model = expression("log(1 + x)");
    let fill_id = fill_model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Fill {
                value: Literal::Real(0.0),
            },
            dims: vec![DimId(0)],
        },
        SourceSpan::default(),
    );
    let r_fill = rewritten(&fill_model);
    let fill_result = r_fill.replay(|post, _| {
        replace_node(
            post,
            fill_id,
            &ExprKind::Atom {
                atom: Atom::Fill {
                    value: Literal::Real(-0.0),
                },
                dims: vec![DimId(0)],
            },
        );
    });
    assert!(
        matches!(fill_result, Err(CertError::InvalidPostFactors(_))),
        "flipping Atom::Fill +0.0 to -0.0 must be rejected, got {fill_result:?}"
    );
}

#[test]
fn refuses_rewrites_inside_bitwise_equality_operands() {
    // Re-check Finding 4a: `log(1 + -0.0) == 0.0` is true while `log1p(-0.0) == 0.0` is false
    // under bitwise `Eq`. Must NOT rewrite operands of `Eq`/`Ne`.
    for expr in [
        "select(log(1 + x) == 0.0, 1.0, 2.0)",
        "select(exp(x) - 1 == 0.0, 1.0, 2.0)",
        "select(log(1 + x) != 0.0, 1.0, 2.0)",
    ] {
        let model = expression(expr);
        assert!(
            stabilize_fp_expressions(&model.to_constrained_density())
                .expect("ok")
                .is_none(),
            "must refuse rewrite inside bitwise Eq/Ne: {expr}"
        );
    }

    // Re-check Finding 4b: deterministic alias feeding `Eq` must also be protected, and
    // certificate replay must reject a forged rewrite of it.
    let det_eq = potential(
        r"
    z = log(1 + x)
    potential(x) += select(z == 0.0, 1.0, 2.0)
",
    );
    let pre = det_eq.to_constrained_density();
    assert!(
        stabilize_fp_expressions(&pre).expect("ok").is_none(),
        "must refuse rewrite of deterministic alias feeding bitwise Eq"
    );
    let old_init = pre.deterministic_vars[0].init.expect("z init");
    let [x_arg] = FpRewriteRule::LogOneAdd
        .match_lhs(&pre, old_init)
        .expect("matches log(1 + x)")
        .try_into()
        .expect("1 operand");
    let mut forged = pre.clone();
    let new_init = push_map(&mut forged, MapOp::Log1p, vec![x_arg]);
    forged.deterministic_vars[0].init = Some(new_init);
    let sites = vec![FpRewriteSite {
        old_expr: old_init,
        new_expr: new_init,
        rule: FpRewriteRule::LogOneAdd,
    }];
    let forged_result = verify_certificate(&pre, &forged, &seal(&pre, &forged, sites));
    assert!(
        matches!(forged_result, Err(CertError::InvalidFpStabilize(_))),
        "trusted checker must reject forged rewrite of Eq-tainted expression, got {forged_result:?}"
    );

    // Re-check sanity: an unrelated sibling outside `Eq` STILL rewrites cleanly.
    let sibling = expression("select(x == 0.0, 1.0, 2.0) + log(1 + x)");
    let out = stabilize(&sibling);
    assert_eq!(out.sites_rewritten, 1);
}

#[test]
fn refuses_rewrites_tainted_by_unreferenced_arena_eq() {
    // Re-check 2 Finding 1: an ODE RHS stored in `exprs` (not reachable from `factors` /
    // `Call.args`) containing `z == 0.0` must still taint `z = log(1 + x)`.
    let mut ode_like = potential(
        r"
    z = log(1 + x)
    potential(x) += z
",
    );
    let z_var = ode_like.var_by_name("z").expect("z").id;
    let z_ref = ode_like.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(z_var),
            dims: Vec::new(),
        },
        SourceSpan::default(),
    );
    let zero_lit = ode_like.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        SourceSpan::default(),
    );
    let _ode_eq = ode_like.exprs.push(
        ExprKind::Map {
            op: MapOp::Eq,
            args: vec![z_ref, zero_lit],
        },
        SourceSpan::default(),
    );
    assert!(
        stabilize_fp_expressions(&ode_like.to_constrained_density())
            .expect("ok")
            .is_none(),
        "Eq node anywhere in exprs (e.g. user ODE RHS) must taint referenced deterministic var"
    );
}

#[test]
fn refuses_scan_carry_shadowing_of_declared_var() {
    // Re-check 2 Finding 2: a `Scan` whose `carry_var` shadows unit-support parameter `p`
    // invalidates `p`'s `(0, 1)` proof (carry can be `2.0`), so `LogMix` must refuse it.
    let mut scan_shadow = compile(
        r"
model scan_shadow[T]() {
    p: unit ~ beta(1, 1)
    potential(p) += p
}
",
    );
    let p_var = scan_shadow.var_by_name("p").expect("p").id;
    let dim_t = scan_shadow
        .dims
        .iter()
        .find(|d| d.name == "T")
        .expect("T")
        .id;
    let mut push = |kind: ExprKind| scan_shadow.exprs.push(kind, SourceSpan::default());
    let real = |v: f64| ExprKind::Atom {
        atom: Atom::Const(Literal::Real(v)),
        dims: Vec::new(),
    };
    let map = |op: MapOp, args: Vec<ExprId>| ExprKind::Map { op, args };

    let init_two = push(real(2.0));
    let zero_a = push(real(0.0));
    let one_lit = push(real(1.0));
    let p_ref = push(ExprKind::Atom {
        atom: Atom::Ref(p_var),
        dims: Vec::new(),
    });
    let one_minus_p = push(map(MapOp::Sub, vec![one_lit, p_ref]));
    let exp_zero = push(map(MapOp::Exp, vec![zero_a]));
    let term1 = push(map(MapOp::Mul, vec![p_ref, exp_zero]));
    let term2 = push(map(MapOp::Mul, vec![one_minus_p, exp_zero]));
    let sum_terms = push(map(MapOp::Add, vec![term1, term2]));
    let body_log = push(map(MapOp::Log, vec![sum_terms]));
    let scan_node = push(ExprKind::Scan {
        seq_dim: dim_t,
        init: init_two,
        carry_var: p_var,
        body: body_log,
        output: numenomics_model::ScanOutput::Final,
    });
    let pot_idx = scan_shadow
        .factors
        .iter()
        .position(|f| matches!(f.kind, FactorKind::Potential { .. }))
        .expect("potential");
    scan_shadow.factors[pot_idx].kind = FactorKind::Potential {
        expr: scan_node,
        scope: Vec::new(),
        role: numenomics_model::PotentialRole::Raw,
    };
    assert!(
        stabilize_fp_expressions(&scan_shadow.to_constrained_density())
            .expect("ok")
            .is_none(),
        "LogMix must refuse probability proof on VarId shadowed by Scan.carry_var"
    );
}

#[test]
fn refuses_rewrites_when_call_and_bitwise_equality_coexist() {
    // Re-check 3 Finding: implicit dependencies cross opaque `Call` (user ODE) boundaries
    // in both directions (input -> RHS Eq, and captured RHS var -> output Eq).
    // When both `Call` and `Eq`/`Ne` exist in `exprs`, stabilization must not fire.
    let mut model = potential(
        r"
    y0 = log(1 + x)
    potential(x) += y0
",
    );
    let y0_var = model.var_by_name("y0").expect("y0").id;
    let y0_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y0_var),
            dims: Vec::new(),
        },
        SourceSpan::default(),
    );
    let zero = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        SourceSpan::default(),
    );
    // Opaque Call (e.g. ODE solve) + an Eq elsewhere in the arena (either in ODE RHS or on Call output).
    let call_node = model.exprs.push(
        ExprKind::Call {
            kernel: numenomics_model::KernelId("user_ode".to_owned()),
            args: vec![y0_ref],
        },
        SourceSpan::default(),
    );
    let _eq_node = model.exprs.push(
        ExprKind::Map {
            op: MapOp::Eq,
            args: vec![call_node, zero],
        },
        SourceSpan::default(),
    );
    let pre = model.to_constrained_density();
    assert!(
        stabilize_fp_expressions(&pre).expect("ok").is_none(),
        "must refuse stabilization when opaque Call and bitwise Eq coexist in arena"
    );
}

#[test]
fn compile_plan_wires_pass1_to_fixed_point_composes_with_pass4_and_skips_in_black_box() {
    // 1. Default compile_plan fires Pass 1 + Pass 4 on REGRESSION and replays cleanly.
    let reg = compile(REGRESSION);
    let plan = compile_plan(&reg, CompileOptions::default()).expect("compile_plan");
    assert_eq!(plan.fp_stabilizations.len(), 1);
    assert_eq!(plan.fp_stabilizations[0].sites_rewritten, 3);
    assert_eq!(plan.eliminations.len(), 1);
    assert!(
        plan.decisions.iter().any(|d| d.pass == 1
            && d.rule.0 == RULE_FP_STABILIZE
            && d.status == DecisionStatus::Fired),
        "expected Pass 1 fired decision in {:?}",
        plan.decisions
    );

    let steps = plan.replay_certificates().expect("replay_certificates");
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0].pass, 1);
    assert_eq!(steps[0].certificate.rule_id, RULE_FP_STABILIZE);
    assert_eq!(steps[0].target, "3 expr(s)");
    assert_eq!(steps[1].pass, 4);
    assert_eq!(steps[1].certificate.rule_id, RULE_LOGQUAD_BLOCK_DIAG);
    assert_eq!(steps[1].target, "alpha");

    // Tampering with post_constrained breaks terminal hash verification in replay_certificates.
    let mut tampered = plan.clone();
    tampered.post_constrained = tampered.pre_density.clone();
    assert_eq!(
        tampered.replay_certificates().unwrap_err(),
        CertError::PostDensityHashMismatch
    );

    // 2. Multi-round fixed point: `log(1 + -sigmoid(x))` takes 2 Pass 1 rounds.
    let two_round = compile(
        r"
model two_round() {
    x ~ normal(0, 1)
    potential(x) += log(1 + -sigmoid(x))
}
",
    );
    let two_plan = compile_plan(&two_round, CompileOptions::default()).expect("compile two_round");
    assert_eq!(two_plan.fp_stabilizations.len(), 2);
    let two_steps = two_plan
        .replay_certificates()
        .expect("replay multi-round Pass 1");
    assert_eq!(two_steps.len(), 2);
    assert!(two_steps.iter().all(|s| s.pass == 1));
    assert!(
        stabilize_fp_expressions(&two_plan.post_constrained)
            .expect("ok")
            .is_none(),
        "must reach fixed point"
    );

    // 3. `optimize == 0` and `compile_black_box` skip Pass 1 completely.
    let opt0 = compile_plan(
        &reg,
        CompileOptions {
            optimize: 0,
            certified: true,
            ..CompileOptions::default()
        },
    )
    .expect("optimize=0");
    assert!(opt0.fp_stabilizations.is_empty());
    assert!(opt0.eliminations.is_empty());
    assert!(opt0.replay_certificates().expect("replay opt0").is_empty());

    let bb = compile_black_box(&reg).expect("compile_black_box");
    assert!(bb.fp_stabilizations.is_empty());
    assert!(bb.eliminations.is_empty());
    assert!(bb.replay_certificates().expect("replay bb").is_empty());
}

#[test]
fn vectorized_log_add_exp_select_binds_and_matches_ref_value_and_gradients() {
    let model = compile(
        r"
model vec_log_add_exp[N]() {
    a: real[N] ~ normal(0, 5)
    b: real[N] ~ normal(0, 5)
    potential(a, b) += sum(log(exp(a) + exp(b)))
}
",
    );
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    assert_eq!(plan.fp_stabilizations.len(), 1);
    let CertWitness::FpStabilize(witness) = &plan.fp_stabilizations[0].certificate.witness else {
        panic!("expected FpStabilize witness");
    };
    assert_eq!(witness.sites.len(), 1);
    assert_eq!(witness.sites[0].rule, FpRewriteRule::LogAddExpSelect);
    assert_eq!(
        plan.replay_certificates()
            .expect("replay_certificates")
            .len(),
        1
    );

    let mut bound = BoundData::new();
    bound.dim_sizes.insert("N".to_owned(), 4);
    let posterior = ReducedPosterior::bind(plan, &bound).expect("ReducedPosterior::bind");
    let mut evaluator = posterior.evaluator();

    // Mix of a > b, a < b, a == b, and negative values.
    let a = [1.7_f64, -0.8, 0.5, -2.3];
    let b = [-0.4_f64, 1.2, 0.5, -0.9];
    let q: Vec<f64> = a.iter().chain(&b).copied().collect();
    let mut grad = vec![0.0_f64; q.len()];
    let got_val = finite(&evaluator.value_grad(&q, &mut grad));

    let ref_data = DataEnv::default().with_dim("N", 4);
    let eval_ref = |qv: &[f64]| {
        let params = ParamEnv::default()
            .with_reals("a", qv[..4].to_vec())
            .with_reals("b", qv[4..].to_vec());
        finite(&RefInterpreter::new(&model).eval_log_density(&ref_data, &params))
    };
    let ref_val = eval_ref(&q);
    assert!(
        (got_val - ref_val).abs() < 1e-12,
        "value mismatch: got {got_val}, ref {ref_val}, diff {:e}",
        (got_val - ref_val).abs()
    );

    // Check analytical gradients against central finite differences of RefInterpreter.
    let eps = 1e-6_f64;
    for i in 0..q.len() {
        let mut qp = q.clone();
        let mut qm = q.clone();
        qp[i] += eps;
        qm[i] -= eps;
        let fd = (eval_ref(&qp) - eval_ref(&qm)) / (2.0 * eps);
        assert!(
            (grad[i] - fd).abs() < 1e-8,
            "grad[{i}] mismatch: analytical {}, fd {fd}, diff {:e}",
            grad[i],
            (grad[i] - fd).abs()
        );
    }

    // Extreme magnitudes: naive `log(exp(a) + exp(b))` overflows/underflows, stabilized stays exact.
    let extreme_a = [1000.0_f64, -1000.0, 1000.0, -1000.0];
    let extreme_b = [-1000.0_f64, 1000.0, 1000.0, -1000.0];
    let q_ext: Vec<f64> = extreme_a.iter().chain(&extreme_b).copied().collect();
    let mut grad_ext = vec![0.0_f64; q_ext.len()];
    let val_ext = finite(&evaluator.value_grad(&q_ext, &mut grad_ext));
    let normal_lp =
        |x: f64| -0.5 * (std::f64::consts::TAU.ln()) - 5.0_f64.ln() - 0.5 * (x / 5.0).powi(2);
    let expected_ext: f64 = q_ext.iter().copied().map(normal_lp).sum::<f64>()
        + 1000.0
        + 1000.0
        + (1000.0 + LN_2)
        + (-1000.0 + LN_2);
    assert!(
        (val_ext - expected_ext).abs() < 1e-9,
        "extreme value mismatch: got {val_ext}, want {expected_ext}"
    );
    assert!(
        grad_ext.iter().all(|g| g.is_finite()),
        "non-finite extreme gradient: {grad_ext:?}"
    );
}

#[test]
fn lower_select_rejects_misaligned_and_scalar_then_tensor_layouts() {
    // Transposed `else` branch `[J, I]` vs condition `[I, J]` is rejected by Pass 0 up front
    // AND refused at bind on unchecked IR.
    let transposed_else_src = r"
model transposed_else[I, J](b: real[J, I]) {
    a: real[I, J] ~ normal(0, 1)
    potential(a) += sum(select(a > 0, a, b))
}
";
    assert!(
        compile_source(transposed_else_src, &ModuleRegistry::new(), None).is_err(),
        "Pass 0 must reject transposed else layout [J, I] vs cond [I, J]"
    );
    let transposed_else = compile(
        r"
model transposed_else[I, J](b: real[I, J]) {
    a: real[I, J] ~ normal(0, 1)
    potential(a) += sum(select(a > 0, a, b))
}
",
    );
    let mut plan = compile_plan(&transposed_else, CompileOptions::default()).expect("compile");
    plan.post_constrained
        .data_vars
        .iter_mut()
        .find(|v| v.name == "b")
        .expect("b")
        .ty
        .dims
        .reverse();
    let mut bound = BoundData::new();
    bound.dim_sizes.insert("I".to_owned(), 2);
    bound.dim_sizes.insert("J".to_owned(), 2);
    bound.reals.insert("b".to_owned(), vec![1.0, 2.0, 3.0, 4.0]);
    assert!(
        ReducedPosterior::bind(plan, &bound).is_err(),
        "vectorized select must reject transposed else layout [J, I] vs cond [I, J]"
    );

    // Scalar `then` with vector condition `[I]` now broadcasts cleanly in both `RefInterpreter`
    // and `lower_select` and must match exactly.
    let scalar_then = compile(
        r"
model scalar_then[I]() {
    a: real[I] ~ normal(0, 1)
    potential(a) += sum(select(a > 0, 1.0, a))
}
",
    );
    let scalar_then_plan = compile_plan(&scalar_then, CompileOptions::default()).expect("compile");
    let mut scalar_then_bound = BoundData::new();
    scalar_then_bound.dim_sizes.insert("I".to_owned(), 3);
    let scalar_then_post =
        ReducedPosterior::bind(scalar_then_plan, &scalar_then_bound).expect("bind scalar_then");
    let mut ev = scalar_then_post.evaluator();
    let q = [-0.5, 0.25, 1.2];
    let mut g = [0.0; 3];
    let Outcome::Finite(lp_c) = ev.value_grad(&q, &mut g) else {
        panic!("expected finite lp for scalar_then");
    };
    let ref_data = DataEnv::new().with_dim("I", 3);
    let ref_params = ParamEnv::new().with_reals("a", q.to_vec());
    let Outcome::Finite(lp_r) =
        RefInterpreter::new(&scalar_then).eval_log_density(&ref_data, &ref_params)
    else {
        panic!("expected finite ref lp for scalar_then");
    };
    assert!((lp_c - lp_r).abs() < 1e-12, "lp_c={lp_c} lp_r={lp_r}");

    // Scalar condition with transposed branches `[I, J]` vs `[J, I]` is rejected by Pass 0
    // AND refused at bind on unchecked IR.
    let scalar_cond_transposed_src = r"
model scalar_cond_transposed[I, J](b: real[J, I]) {
    s ~ normal(0, 1)
    a: real[I, J] ~ normal(0, 1)
    potential(s, a) += sum(select(s > 0, a, b))
}
";
    assert!(
        compile_source(scalar_cond_transposed_src, &ModuleRegistry::new(), None).is_err(),
        "Pass 0 must reject scalar select with transposed branch layouts [I, J] vs [J, I]"
    );
    let scalar_cond_transposed = compile(
        r"
model scalar_cond_transposed[I, J](b: real[I, J]) {
    s ~ normal(0, 1)
    a: real[I, J] ~ normal(0, 1)
    potential(s, a) += sum(select(s > 0, a, b))
}
",
    );
    let mut scalar_cond_plan =
        compile_plan(&scalar_cond_transposed, CompileOptions::default()).expect("compile");
    scalar_cond_plan
        .post_constrained
        .data_vars
        .iter_mut()
        .find(|v| v.name == "b")
        .expect("b")
        .ty
        .dims
        .reverse();
    assert!(
        ReducedPosterior::bind(scalar_cond_plan, &bound).is_err(),
        "scalar select must reject transposed branch layouts [I, J] vs [J, I]"
    );
}
