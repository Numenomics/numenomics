use std::time::Instant;

use super::*;
use numenomics_cascade::target::Target;
use numenomics_core::oracle::{ExactNorm, NormGuard, NormalizationProvenance};
use numenomics_model::{
    Atom, DistFamily, Dtype, ExprKind, FactorKind, Model, Size, Support, VarKind,
};
use numenomics_passes::provenance::collect_verified_data_vars;
use numenomics_passes::{BoundData, compile_black_box};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde_json::json;

#[test]
fn audit_provenance_rejects_partial_prior_arguments_and_wrappers() {
    let audit_src = |src: &str, name: &str| {
        let model = compile_source(src, &ModuleRegistry::new(), Some(name))
            .unwrap_or_else(|e| panic!("compile {name}: {e:?}"));
        audit_normalization_provenance(&model, false)
    };

    // Regression #329: partial location `log(x)` on unconstrained `x: real` cuts prior mass
    // to 1/2 (biasing log Z by ln 2) and must be Unknown.
    assert_eq!(
        audit_src(
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(log(x), 1.0) }",
            "m"
        ),
        NormalizationProvenance::Unknown,
        "normal(log(x), 1) with x: real must NOT be certified Exact"
    );

    // Regression #329: `exp(log(x))` / `softplus(log(x))` on unconstrained `x: real` must NOT
    // treat `exp`/`softplus` as unconditionally positive without checking the inner argument.
    assert_eq!(
        audit_src(
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(0.0, exp(log(x))) }",
            "m"
        ),
        NormalizationProvenance::Unknown,
        "normal(0, exp(log(x))) with x: real must NOT be certified Exact"
    );
    assert_eq!(
        audit_src(
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(0.0, softplus(log(x))) }",
            "m"
        ),
        NormalizationProvenance::Unknown,
        "normal(0, softplus(log(x))) with x: real must NOT be certified Exact"
    );

    // Other partial ops on unconstrained `x: real`: sqrt, division, logit, log1p, lgamma,
    // non-integer pow, and deterministic indirection.
    for (label, src) in [
        (
            "sqrt(real)",
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(sqrt(x), 1.0) }",
        ),
        (
            "div by real",
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(1.0 / x, 1.0) }",
        ),
        (
            "logit(real)",
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(logit(x), 1.0) }",
        ),
        (
            "log1p(real)",
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(log1p(x), 1.0) }",
        ),
        (
            "lgamma(real)",
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(lgamma(x), 1.0) }",
        ),
        (
            "real^1.5",
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(x ^ 1.5, 1.0) }",
        ),
        (
            "det indirection",
            "model m { x ~ normal(0.0, 1.0)\n m_loc = log(x)\n y ~ normal(m_loc, 1.0) }",
        ),
    ] {
        assert_eq!(
            audit_src(src, "m"),
            NormalizationProvenance::Unknown,
            "{label} must NOT be certified Exact"
        );
    }

    // Valid total priors must remain Exact.
    for (label, src) in [
        (
            "normal(log(positive), 1)",
            "model m { x: positive ~ half_normal(1.0)\n y ~ normal(log(x), 1.0) }",
        ),
        (
            "normal(0, exp(log(positive)))",
            "model m { x: positive ~ half_normal(1.0)\n y ~ normal(0.0, exp(log(x))) }",
        ),
        (
            "normal(sqrt(positive), 1 / positive)",
            "model m { x: positive ~ half_normal(1.0)\n y ~ normal(sqrt(x), 1.0 / x) }",
        ),
        (
            "normal(sqrt(x^2), 1 / (x^2 + 1))",
            "model m { x ~ normal(0.0, 1.0)\n y ~ normal(sqrt(x ^ 2), 1.0 / (x ^ 2 + 1.0)) }",
        ),
        (
            "normal(logit(unit), 1)",
            "model m { p: unit ~ beta(2.0, 2.0)\n y ~ normal(logit(p), 1.0) }",
        ),
        (
            "normal(log1p(positive), 1)",
            "model m { x: positive ~ half_normal(1.0)\n y ~ normal(log1p(x), 1.0) }",
        ),
    ] {
        assert_eq!(
            audit_src(src, "m"),
            NormalizationProvenance::Exact,
            "valid total prior `{label}` should remain Exact"
        );
    }
}

#[test]
fn audit_provenance_rejects_partial_support_bound() {
    use numenomics_model::{FactorRole, Literal, MapOp, SourceSpan, Stage, Ty};

    // Partial support bound `Lower(log(x))` with `x: real` on Model IR -> Unknown.
    let mut m = Model::new("partial_bound", None, SourceSpan::SYNTHETIC);
    let x = m.add_var(
        "x",
        VarKind::Param,
        Ty::scalar_real(Stage::Param),
        None,
        SourceSpan::SYNTHETIC,
    );
    let x_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let log_x = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Log,
            args: vec![x_ref],
        },
        SourceSpan::SYNTHETIC,
    );
    let zero = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let one = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let y = m.add_var(
        "y",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Lower(log_x),
            stage: Stage::Param,
        },
        None,
        SourceSpan::SYNTHETIC,
    );
    let y_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(y),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    m.add_factor(
        Vec::new(),
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: x_ref,
            args: vec![zero, one],
            role: FactorRole::Latent,
        },
        SourceSpan::SYNTHETIC,
    );
    m.add_factor(
        Vec::new(),
        FactorKind::Dist {
            family: DistFamily::HalfNormal,
            value: y_ref,
            args: vec![one],
            role: FactorRole::Latent,
        },
        SourceSpan::SYNTHETIC,
    );
    assert_eq!(
        audit_normalization_provenance(&m, false),
        NormalizationProvenance::Unknown
    );
}

#[test]
fn audit_provenance_rejects_sigmoid_of_partial_arg() {
    use numenomics_model::{DimKind, FactorRole, Literal, MapOp, SourceSpan, Stage, Ty};

    // `z: finite[2] ~ bernoulli(sigmoid(log(x)))` with `x: real` -> Unknown.
    let mut m = Model::new("sigmoid_log_real", None, SourceSpan::SYNTHETIC);
    let bin = m.add_dim("B", Size::Static(2), DimKind::Set, SourceSpan::SYNTHETIC);
    let x = m.add_var(
        "x",
        VarKind::Param,
        Ty::scalar_real(Stage::Param),
        None,
        SourceSpan::SYNTHETIC,
    );
    let z = m.add_var(
        "z",
        VarKind::Param,
        Ty {
            dtype: Dtype::Int,
            dims: Vec::new(),
            support: Support::Finite(bin),
            stage: Stage::Param,
        },
        None,
        SourceSpan::SYNTHETIC,
    );
    let x_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let z_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(z),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let zero = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let one = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let log_x = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Log,
            args: vec![x_ref],
        },
        SourceSpan::SYNTHETIC,
    );
    let sig_log_x = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Sigmoid,
            args: vec![log_x],
        },
        SourceSpan::SYNTHETIC,
    );
    m.add_factor(
        Vec::new(),
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: x_ref,
            args: vec![zero, one],
            role: FactorRole::Latent,
        },
        SourceSpan::SYNTHETIC,
    );
    m.add_factor(
        Vec::new(),
        FactorKind::Dist {
            family: DistFamily::Bernoulli,
            value: z_ref,
            args: vec![sig_log_x],
            role: FactorRole::Latent,
        },
        SourceSpan::SYNTHETIC,
    );
    assert_eq!(
        audit_normalization_provenance(&m, false),
        NormalizationProvenance::Unknown,
        "bernoulli(sigmoid(log(x))) with x: real must NOT be certified Exact"
    );
}

#[test]
fn audit_provenance_enforces_finite_cardinality_for_bernoulli() {
    use numenomics_model::{DimKind, FactorRole, Literal, SourceSpan, Stage, Ty};

    let make_bernoulli_model = |size: Size, logit: bool| {
        let mut m = Model::new("bern_fin", None, SourceSpan::SYNTHETIC);
        let d = m.add_dim("D", size, DimKind::Set, SourceSpan::SYNTHETIC);
        let z = m.add_var(
            "z",
            VarKind::Param,
            Ty {
                dtype: Dtype::Int,
                dims: Vec::new(),
                support: Support::Finite(d),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let z_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(z),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let arg = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(if logit { 0.0 } else { 0.5 })),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            Vec::new(),
            FactorKind::Dist {
                family: if logit {
                    DistFamily::BernoulliLogit
                } else {
                    DistFamily::Bernoulli
                },
                value: z_ref,
                args: vec![arg],
                role: FactorRole::Latent,
            },
            SourceSpan::SYNTHETIC,
        );
        m
    };

    // Bernoulli / BernoulliLogit require exact static cardinality 2.
    assert_eq!(
        audit_normalization_provenance(&make_bernoulli_model(Size::Static(2), false), false),
        NormalizationProvenance::Exact
    );
    assert_eq!(
        audit_normalization_provenance(&make_bernoulli_model(Size::Static(2), true), false),
        NormalizationProvenance::Exact
    );
    for bad_size in [
        Size::Static(0),
        Size::Static(1),
        Size::Static(3),
        Size::Dynamic("D".to_owned()),
    ] {
        assert_eq!(
            audit_normalization_provenance(&make_bernoulli_model(bad_size.clone(), false), false),
            NormalizationProvenance::Unknown,
            "bernoulli with Finite({bad_size:?}) must be Unknown"
        );
        assert_eq!(
            audit_normalization_provenance(&make_bernoulli_model(bad_size.clone(), true), false),
            NormalizationProvenance::Unknown,
            "bernoulli_logit with Finite({bad_size:?}) must be Unknown"
        );
    }
}

#[test]
fn audit_provenance_enforces_finite_cardinality_for_categorical() {
    use numenomics_model::{DimKind, FactorRole, Literal, SourceSpan, Stage, Ty};

    let make_categorical_model = |k_size: Size, mismatched: bool| {
        let mut m = Model::new("cat_fin", None, SourceSpan::SYNTHETIC);
        let k = m.add_dim("K", k_size, DimKind::Set, SourceSpan::SYNTHETIC);
        let z_dim = if mismatched {
            m.add_dim("M", Size::Static(4), DimKind::Set, SourceSpan::SYNTHETIC)
        } else {
            k
        };
        let pi = m.add_var(
            "pi",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![k],
                support: Support::Simplex(k),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let z = m.add_var(
            "z",
            VarKind::Param,
            Ty {
                dtype: Dtype::Int,
                dims: Vec::new(),
                support: Support::Finite(z_dim),
                stage: Stage::Param,
            },
            None,
            SourceSpan::SYNTHETIC,
        );
        let pi_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(pi),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let z_ref = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(z),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let alpha = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(1.0)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            Vec::new(),
            FactorKind::Dist {
                family: DistFamily::Dirichlet,
                value: pi_ref,
                args: vec![alpha],
                role: FactorRole::Latent,
            },
            SourceSpan::SYNTHETIC,
        );
        m.add_factor(
            Vec::new(),
            FactorKind::Dist {
                family: DistFamily::Categorical,
                value: z_ref,
                args: vec![pi_ref],
                role: FactorRole::Latent,
            },
            SourceSpan::SYNTHETIC,
        );
        m
    };

    assert_eq!(
        audit_normalization_provenance(&make_categorical_model(Size::Static(3), false), false),
        NormalizationProvenance::Exact
    );
    assert_eq!(
        audit_normalization_provenance(
            &make_categorical_model(Size::Dynamic("K".to_owned()), false),
            false
        ),
        NormalizationProvenance::Exact
    );
    assert_eq!(
        audit_normalization_provenance(&make_categorical_model(Size::Static(3), true), false),
        NormalizationProvenance::Unknown,
        "categorical with Finite(M) != probs dim K must be Unknown"
    );
    assert_eq!(
        audit_normalization_provenance(&make_categorical_model(Size::Static(0), false), false),
        NormalizationProvenance::Unknown,
        "categorical with empty Static(0) support must be Unknown"
    );
}

#[test]
fn audit_provenance_enforces_finite_cardinality_for_categorical_logit() {
    use numenomics_model::{DimKind, FactorRole, Literal, SourceSpan, Stage, Ty};

    let make_cat_logit_model = |mismatched: bool| {
        let span = SourceSpan::SYNTHETIC;
        let mut m = Model::new("cat_logit_fin", None, span);
        let k = m.add_dim("K", Size::Static(3), DimKind::Set, span);
        let z_dim = if mismatched {
            m.add_dim("M", Size::Static(2), DimKind::Set, span)
        } else {
            k
        };
        let logits = m.add_var(
            "logits",
            VarKind::Param,
            Ty {
                dtype: Dtype::Real,
                dims: vec![k],
                support: Support::Real,
                stage: Stage::Param,
            },
            None,
            span,
        );
        let z = m.add_var(
            "z",
            VarKind::Param,
            Ty {
                dtype: Dtype::Int,
                dims: Vec::new(),
                support: Support::Finite(z_dim),
                stage: Stage::Param,
            },
            None,
            span,
        );
        let atom = |m: &mut Model, a: Atom| {
            m.exprs.push(
                ExprKind::Atom {
                    atom: a,
                    dims: Vec::new(),
                },
                span,
            )
        };
        let k_idx = atom(&mut m, Atom::PlateIndex(k));
        let logits_ref = atom(&mut m, Atom::Ref(logits));
        let logits_k = m.exprs.push(
            ExprKind::Gather {
                source: logits_ref,
                dim: k,
                axis: 0,
                index: k_idx,
            },
            span,
        );
        let z_ref = atom(&mut m, Atom::Ref(z));
        let zero = atom(&mut m, Atom::Const(Literal::Real(0.0)));
        let one = atom(&mut m, Atom::Const(Literal::Real(1.0)));
        m.add_factor(
            vec![k],
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: logits_k,
                args: vec![zero, one],
                role: FactorRole::Latent,
            },
            span,
        );
        m.add_factor(
            Vec::new(),
            FactorKind::Dist {
                family: DistFamily::CategoricalLogit,
                value: z_ref,
                args: vec![logits_ref],
                role: FactorRole::Latent,
            },
            span,
        );
        m
    };

    assert_eq!(
        audit_normalization_provenance(&make_cat_logit_model(false), false),
        NormalizationProvenance::Exact
    );
    assert_eq!(
        audit_normalization_provenance(&make_cat_logit_model(true), false),
        NormalizationProvenance::Unknown,
        "categorical_logit with Finite(M) != logits dim K must be Unknown"
    );
}

#[test]
fn audit_provenance_validates_bound_data_supports() {
    let src = r"
model positive_data_shift(d: positive) {
    x: positive ~ half_normal(1.0)
    y ~ normal(log(x + d), 1.0)
}
";
    let model = compile_source(src, &ModuleRegistry::new(), Some("positive_data_shift"))
        .expect("compile positive_data_shift");

    // (a) Standalone audit without BoundData must NOT trust unverified `d: positive`.
    assert_eq!(
        audit_normalization_provenance(&model, false),
        NormalizationProvenance::Unknown,
        "standalone audit must not trust unverified VarKind::Data declared support"
    );

    // (b) `from_plan` with out-of-support `d = -1.0` or boundary `d = 0.0` must return Unknown.
    for bad_d in [-1.0, 0.0] {
        let sess_bad = NativeCascadeSession::open_num_source(
            src,
            None,
            &json!({ "d": bad_d }),
            CascadeRegime::FullNative,
        )
        .expect("open positive_data_shift with invalid d");
        assert_eq!(
            sess_bad.provenance(),
            NormalizationProvenance::Unknown,
            "from_plan with violating d = {bad_d} must downgrade provenance to Unknown"
        );
    }

    // (c) `from_plan` with valid `d = 2.0` retains Exact.
    let sess_ok = NativeCascadeSession::open_num_source(
        src,
        None,
        &json!({ "d": 2.0 }),
        CascadeRegime::FullNative,
    )
    .expect("open positive_data_shift with valid d");
    assert_eq!(
        sess_ok.provenance(),
        NormalizationProvenance::Exact,
        "from_plan with verified d = 2.0 should retain Exact provenance"
    );

    // Non-finite bound data must also be downgraded to Unknown.
    let mut nan_data = BoundData::new();
    nan_data.reals.insert("d".to_owned(), vec![f64::NAN]);
    assert_eq!(
        audit_normalization_provenance_with_data(&model, &nan_data, false),
        NormalizationProvenance::Unknown,
        "NaN bound data must downgrade provenance to Unknown"
    );

    // Simplex data validation for Categorical prior.
    let cat_src = r"
model cat_data[K](pi: simplex[K]) {
    z: finite[K] ~ categorical(pi)
}
";
    let cat_model =
        compile_source(cat_src, &ModuleRegistry::new(), Some("cat_data")).expect("compile");
    assert_eq!(
        audit_normalization_provenance(&cat_model, false),
        NormalizationProvenance::Unknown,
        "standalone audit must not trust unverified simplex data"
    );
    let mut good_simplex = BoundData::new().with_dim("K", 3);
    good_simplex
        .reals
        .insert("pi".to_owned(), vec![0.2, 0.3, 0.5]);
    assert_eq!(
        audit_normalization_provenance_with_data(&cat_model, &good_simplex, false),
        NormalizationProvenance::Exact
    );
    let mut bad_simplex = BoundData::new().with_dim("K", 3);
    bad_simplex
        .reals
        .insert("pi".to_owned(), vec![0.5, 0.5, 0.5]);
    assert_eq!(
        audit_normalization_provenance_with_data(&cat_model, &bad_simplex, false),
        NormalizationProvenance::Unknown
    );
}

#[test]
fn audit_provenance_memoizes_deep_shared_deterministic_dag() {
    use std::fmt::Write;

    let build_doubling_dag = |positive_base: bool| {
        let mut src = String::from("model deep_dag {\n");
        if positive_base {
            src.push_str("    a0: positive ~ half_normal(1.0)\n");
        } else {
            src.push_str("    a0 ~ normal(0.0, 1.0)\n");
        }
        for i in 1..=35 {
            let prev = i - 1;
            let _ = writeln!(src, "    a{i} = a{prev} + a{prev}");
        }
        src.push_str("    y ~ normal(a35, a35)\n}\n");
        compile_source(&src, &ModuleRegistry::new(), Some("deep_dag"))
            .expect("compile 35-layer doubling DAG")
    };

    let t0 = Instant::now();
    let pos_dag = build_doubling_dag(true);
    assert_eq!(
        audit_normalization_provenance(&pos_dag, false),
        NormalizationProvenance::Exact
    );
    let real_dag = build_doubling_dag(false);
    assert_eq!(
        audit_normalization_provenance(&real_dag, false),
        NormalizationProvenance::Unknown
    );
    assert!(
        t0.elapsed().as_secs_f64() < 2.0,
        "35-layer doubling DAG provenance audit must run in linear time, took {:?}",
        t0.elapsed()
    );
}

#[test]
fn audit_provenance_rejects_logit_of_sigmoid() {
    for src in [
        "model m { x ~ normal(0.0, 1.0)\n y ~ normal(logit(sigmoid(x)), 1.0) }",
        "model m { x: positive ~ half_normal(1.0)\n y ~ normal(logit(sigmoid(x)), 1.0) }",
    ] {
        let model = compile_source(src, &ModuleRegistry::new(), Some("m")).expect("compile");
        assert_eq!(
            audit_normalization_provenance(&model, false),
            NormalizationProvenance::Unknown,
            "logit(sigmoid(x)) saturates to 1.0 in f64 for |x| > 37 and must be Unknown"
        );
    }
}

#[test]
fn audit_provenance_handles_zero_outer_simplex_and_empty_dynamic_reductions() {
    // 1. Direct [0, K] Simplex(K) validation must iterate 0 times without indexing empty slice.
    let simplex_src = r"
model zero_outer_simplex[N, K](pi: simplex[K][N]) {
    x ~ normal(0.0, 1.0)
}
";
    let simplex_model = compile_source(
        simplex_src,
        &ModuleRegistry::new(),
        Some("zero_outer_simplex"),
    )
    .expect("compile");
    let empty_simplex_data = BoundData::new()
        .with_dim("N", 0)
        .with_dim("K", 3)
        .with_reals("pi", Vec::new());
    let verified = collect_verified_data_vars(&simplex_model, &empty_simplex_data);
    let pi_id = simplex_model
        .vars
        .iter()
        .find(|v| v.name == "pi")
        .expect("pi var")
        .id;
    assert!(
        verified.contains(&pi_id),
        "[0, 3] Simplex(3) must validate vacuously without panicking"
    );

    // 2. Empty dynamic reduction (`d: positive[N]` with `N = 0`) must downgrade provenance
    // to `Unknown` at audit time instead of assuming non-empty reduction.
    let dyn_red_src = r"
model dyn_red[N](d: positive[N]) {
    x ~ normal(0.0, sum(d))
}
";
    let dyn_red_model =
        compile_source(dyn_red_src, &ModuleRegistry::new(), Some("dyn_red")).expect("compile");
    let empty_data = BoundData::new()
        .with_dim("N", 0)
        .with_reals("d", Vec::new());
    assert_eq!(
        audit_normalization_provenance_with_data(&dyn_red_model, &empty_data, false),
        NormalizationProvenance::Unknown,
        "sum(d) over dynamic N = 0 must downgrade to Unknown"
    );

    let nonempty_data = BoundData::new()
        .with_dim("N", 2)
        .with_reals("d", vec![0.5, 1.5]);
    assert_eq!(
        audit_normalization_provenance_with_data(&dyn_red_model, &nonempty_data, false),
        NormalizationProvenance::Exact,
        "sum(d) over dynamic N = 2 with positive data must remain Exact"
    );

    // 3. Standalone `audit_normalization_provenance` (without BoundData) must NOT certify
    //    dynamic reductions (`sum(exp(d))`, `mean(d)`) as Exact because N = 0 is possible.
    for (name, src) in [
        (
            "dyn_sum_exp",
            "model dyn_sum_exp[N](d: real[N]) {\n    x ~ normal(0.0, sum(exp(d)))\n}\n",
        ),
        (
            "dyn_mean",
            "model dyn_mean[N](d: real[N]) {\n    x ~ normal(mean(d), 1.0)\n}\n",
        ),
    ] {
        let model = compile_source(src, &ModuleRegistry::new(), Some(name)).expect("compile");
        assert_eq!(
            audit_normalization_provenance(&model, false),
            NormalizationProvenance::Unknown,
            "standalone audit of `{name}` with dynamic N must downgrade to Unknown"
        );
        let zero_bound = BoundData::new()
            .with_dim("N", 0)
            .with_reals("d", Vec::new());
        assert_eq!(
            audit_normalization_provenance_with_data(&model, &zero_bound, false),
            NormalizationProvenance::Unknown,
            "bound N = 0 for `{name}` must downgrade to Unknown"
        );
        let pos_bound = BoundData::new()
            .with_dim("N", 2)
            .with_reals("d", vec![-0.5, 0.5]);
        assert_eq!(
            audit_normalization_provenance_with_data(&model, &pos_bound, false),
            NormalizationProvenance::Exact,
            "bound N = 2 for `{name}` must certify Exact"
        );
    }
}

#[test]
fn reduced_posterior_target_norm_guard_boundary_enforces_exact_vs_unknown() {
    use numenomics_core::oracle::NormalizationError;

    let src = r"
model norm_guard_check {
    x ~ normal(0.0, 1.0)
    y ~ normal(x, 1.0)
}
";
    let model =
        compile_source(src, &ModuleRegistry::new(), Some("norm_guard_check")).expect("compile");
    let plan = compile_black_box(&model).expect("compile plan");
    let posterior = Arc::new(
        ReducedPosterior::bind_with_stan_tp(plan, &BoundData::new(), false).expect("bind"),
    );

    let exact_target =
        ReducedPosteriorTarget::new(Arc::clone(&posterior), NormalizationProvenance::Exact);
    let exact_guard = NormGuard::<_, ExactNorm>::try_exact(&exact_target)
        .expect("Exact ReducedPosteriorTarget must lift to ExactNorm");
    assert!(exact_guard.is_exact());
    assert_eq!(exact_guard.dim(), 2);

    let unknown_target =
        ReducedPosteriorTarget::new(Arc::clone(&posterior), NormalizationProvenance::Unknown);
    assert_eq!(
        NormGuard::<_, ExactNorm>::try_exact(&unknown_target).unwrap_err(),
        NormalizationError::NotExact {
            actual: NormalizationProvenance::Unknown,
        }
    );

    let unnorm_target = ReducedPosteriorTarget::new(
        Arc::clone(&posterior),
        NormalizationProvenance::Unnormalized,
    );
    assert_eq!(
        NormGuard::<_, ExactNorm>::try_exact(&unnorm_target).unwrap_err(),
        NormalizationError::NotExact {
            actual: NormalizationProvenance::Unnormalized,
        }
    );
}

#[test]
fn cascade_samples_nested_algebra_solver_and_stiff_ode_bdf_posterior() {
    // Nested model: `algebra_solver` solves for equilibrium initial state `y_eq` from
    // parameters `(a, b)`, and stiff `ode_bdf` integrates a two-pool decay from `y_eq`.
    let src = r"
model nested_alg_bdf[seq Time, seq State = 2](
    y_guess: real[State],
    t0: real,
    ts: real[Time],
    y_obs: real[Time]
) {
    a: positive ~ log_normal(1.2, 0.3)
    b: positive ~ log_normal(-0.5, 0.3)
    k_fast: positive ~ log_normal(4.0, 0.5)
    k_slow: positive ~ log_normal(-1.5, 0.4)
    sigma: positive ~ exponential(2.0)

    y_eq = algebra_solver(y_guess) with |y| {
        vec_like(y, y[0] * y[0] + y[1] - a, exp(b * y[0]) - y[1] - 0.5)
    }
    sol = ode_bdf(y_eq, t0, ts) with |t, s| {
        vec_like(s, -k_fast * s[0], k_fast * s[0] - k_slow * s[1])
    }
    plate i in Time {
        observe y_obs[i] ~ normal(sol[i, 0] + sol[i, 1], sigma)
    }
}
";
    let data = json!({
        "y_guess": [1.2, 1.5],
        "t0": 0.0,
        "ts": [0.1, 0.5, 1.5, 3.0],
        "y_obs": [2.8, 2.5, 2.0, 1.4],
    });
    let session = NativeCascadeSession::open_num_source(
        src,
        Some("nested_alg_bdf"),
        &data,
        CascadeRegime::FullNative,
    )
    .expect("open nested_alg_bdf");
    let run = session
        .run(&NativeRunConfig {
            seed: 42,
            n_chains: 2,
            draws_per_chain: 80,
            max_evals: 20_000,
            threads: Some(1),
            ..NativeRunConfig::default()
        })
        .expect("cascade sample nested_alg_bdf");
    assert!(
        !run.abstained,
        "unexpected abstention: {:?}",
        run.abstain_reason
    );
    let total_draws: usize = run.chains_constrained.iter().map(Vec::len).sum();
    assert!(total_draws >= 80, "expected >= 80 draws, got {total_draws}");
    // All 5 parameters (`a`, `b`, `k_fast`, `k_slow`, `sigma`) are strictly positive;
    // every posterior draw must be finite and positive.
    assert_eq!(session.param_names().len(), 5);
    for chain in &run.chains_constrained {
        for draw in chain {
            assert_eq!(draw.len(), 5);
            for (j, &v) in draw.iter().enumerate() {
                assert!(
                    v.is_finite() && v > 0.0,
                    "bad draw for param[{j}] ({}): {v}",
                    session.param_names()[j]
                );
            }
        }
    }
}
