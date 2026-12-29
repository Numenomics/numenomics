//! [`PlanCache`]: hits, eviction order, and what must not share an entry.

use numenomics_model::{
    Atom, DecisionStatus, ExprKind, Literal, Model, SourceSpan, Stage, Ty, VarKind,
};
use numenomics_passes::{CompileOptions, PassError, PlanCache, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use std::sync::Arc;

const SCHOOLS: &str = r"model schools[School](y: real[School]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
        observe y[g] ~ normal(alpha[g], 1)
    }
    emit school_mean = alpha
}
";

fn model(src: &str) -> Model {
    compile_source(src, &ModuleRegistry::new(), None).expect("compile source")
}

fn prior_model(name: &str) -> Model {
    model(&format!(
        "model {name}(y: real) {{\n    mu ~ normal(0, 5)\n    observe y ~ normal(mu, 1)\n}}\n"
    ))
}

fn opts(optimize: u8, certified: bool) -> CompileOptions {
    CompileOptions {
        optimize,
        certified,
        ..CompileOptions::default()
    }
}

#[test]
fn repeated_lookup_returns_the_same_plan_as_compiling() {
    let mut cache = PlanCache::new();
    assert!(cache.is_empty());
    let schools = model(SCHOOLS);
    let first = cache
        .get_or_compile(&schools, CompileOptions::default())
        .expect("compile");
    assert_eq!((cache.hits(), cache.misses(), cache.len()), (0, 1, 1));

    // An independently lowered, identical source hits as well.
    let second = cache
        .get_or_compile(&model(SCHOOLS), CompileOptions::default())
        .expect("cached");
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!((cache.hits(), cache.misses(), cache.len()), (1, 1, 1));

    let fresh = compile_plan(&schools, CompileOptions::default()).expect("compile");
    assert_eq!(format!("{second:?}"), format!("{fresh:?}"));

    cache.clear();
    assert!(cache.is_empty());
    let third = cache
        .get_or_compile(&schools, CompileOptions::default())
        .expect("recompile");
    assert!(!Arc::ptr_eq(&first, &third));
    assert_eq!((cache.hits(), cache.misses(), cache.len()), (1, 2, 1));
}

#[test]
fn eviction_removes_the_least_recently_used_plan() {
    let [a, b, c] = ["a", "b", "c"].map(prior_model);
    let mut cache = PlanCache::with_capacity(2);
    let mut lookup = |m: &Model| {
        let hits = cache.hits();
        cache
            .get_or_compile(m, CompileOptions::default())
            .expect("compile");
        assert!(cache.len() <= 2);
        cache.hits() > hits
    };
    assert!(!lookup(&a));
    assert!(!lookup(&b));
    assert!(lookup(&a), "a is now the most recently used");
    assert!(!lookup(&c), "c evicts b, not the older-inserted a");
    assert!(lookup(&a));
    assert!(lookup(&c));
    assert!(!lookup(&b), "b was evicted, and now evicts a");
    assert!(lookup(&c));
    assert!(!lookup(&a));
}

#[test]
fn capacity_is_at_least_one() {
    let mut cache = PlanCache::with_capacity(0);
    let a = prior_model("a");
    for _ in 0..2 {
        cache
            .get_or_compile(&a, CompileOptions::default())
            .expect("compile");
    }
    assert_eq!((cache.hits(), cache.len()), (1, 1));
}

#[test]
fn reformatted_source_gets_fresh_spans() {
    let spaced = format!("\n\n\n{}", SCHOOLS.replace("    ", "  "));
    let (original, reformatted) = (model(SCHOOLS), model(&spaced));
    assert_eq!(original.content_hash(), reformatted.content_hash());
    assert_eq!(format_source(&spaced).expect("format"), SCHOOLS);

    let mut cache = PlanCache::new();
    let before = cache
        .get_or_compile(&original, CompileOptions::default())
        .expect("compile");
    let after = cache
        .get_or_compile(&reformatted, CompileOptions::default())
        .expect("compile");
    assert_eq!((cache.hits(), cache.misses()), (0, 2));

    let fresh = compile_plan(&reformatted, CompileOptions::default()).expect("compile");
    assert_eq!(after.decisions, fresh.decisions);
    let fired = |plan: &numenomics_passes::CompiledPlan| {
        plan.decisions
            .iter()
            .find(|d| d.status == DecisionStatus::Fired && !d.spans.is_empty())
            .expect("a fired decision with spans")
            .spans
            .clone()
    };
    assert_ne!(fired(&before), fired(&after));
}

/// Every declaration carries its own span, and each of them reaches the key.
#[test]
fn every_span_is_part_of_the_key() {
    let base = model(SCHOOLS);
    let moved = |span: &mut SourceSpan| span.end += 1;
    let mut variants = vec![base.clone(); 6];
    moved(&mut variants[0].span);
    moved(&mut variants[1].dims[0].span);
    moved(&mut variants[2].vars[0].span);
    moved(&mut variants[3].factors[0].span);
    moved(&mut variants[4].emits[0].span);
    // Expression spans are private to the arena, so rebuild it with the last one moved.
    let last = variants[5].exprs.len() - 1;
    let mut exprs = numenomics_model::ExprStore::new();
    for (i, node) in base.exprs.nodes().iter().enumerate() {
        let mut span = node.span;
        span.end += u32::from(i == last);
        exprs.push(node.kind.clone(), span);
    }
    variants[5].exprs = exprs;

    let mut cache = PlanCache::new();
    cache
        .get_or_compile(&base, CompileOptions::default())
        .expect("compile");
    for (i, variant) in variants.iter().enumerate() {
        assert_eq!(base.content_hash(), variant.content_hash());
        cache
            .get_or_compile(variant, CompileOptions::default())
            .expect("compile");
        assert_eq!(cache.hits(), 0, "span variant {i} is not keyed");
    }
}

#[test]
fn sign_of_a_zero_constant_is_part_of_the_key() {
    let constant = |value: f64| {
        let mut m = Model::new("zero", None, SourceSpan::SYNTHETIC);
        let init = m.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(value)),
                dims: Vec::new(),
            },
            SourceSpan::SYNTHETIC,
        );
        let ty = Ty::scalar_real(Stage::Static);
        m.add_var(
            "c",
            VarKind::Deterministic,
            ty,
            Some(init),
            SourceSpan::SYNTHETIC,
        );
        m
    };
    let (pos, neg) = (constant(0.0), constant(-0.0));
    assert_eq!(pos.content_hash(), neg.content_hash());
    let mut cache = PlanCache::new();
    for m in [&pos, &neg] {
        cache
            .get_or_compile(m, CompileOptions::default())
            .expect("compile");
    }
    assert_eq!((cache.hits(), cache.misses()), (0, 2));
}

#[test]
fn options_are_part_of_the_key_and_optimize_is_reported_verbatim() {
    let schools = model(SCHOOLS);
    let mut cache = PlanCache::new();
    for certified in [true, false] {
        for optimize in 0..=7 {
            let plan = cache
                .get_or_compile(&schools, opts(optimize, certified))
                .expect("compile");
            assert_eq!(plan.optimize, optimize);
        }
    }
    assert_eq!((cache.hits(), cache.misses(), cache.len()), (0, 16, 16));
    let plan = cache
        .get_or_compile(&schools, opts(1, true))
        .expect("cached");
    assert_eq!((plan.optimize, cache.hits()), (1, 1));
}

#[test]
fn failed_compiles_are_not_cached() {
    let mut bad = model(SCHOOLS);
    let duplicate = bad.vars[1].clone();
    bad.vars[2].name = duplicate.name;
    let mut cache = PlanCache::new();
    for attempt in 1..=2 {
        let err = cache
            .get_or_compile(&bad, CompileOptions::default())
            .expect_err("duplicate variable name");
        assert!(matches!(err, PassError::Check(_)), "{err}");
        assert_eq!((cache.hits(), cache.misses()), (0, attempt));
        assert!(cache.is_empty());
    }
}
