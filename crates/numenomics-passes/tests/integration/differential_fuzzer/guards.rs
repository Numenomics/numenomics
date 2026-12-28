//! Oracle 4: Structural complexity & linearity guards.
//!
//! 1. Parameterized `N = 512` plate `select(x[i] > 0, x[i], -x[i])`: asserts `CondBranch`
//!    capture count is `O(1)` (`<= 2`) and `CondBranchBatch` fusion holds (`1` fused batch
//!    of `512` lanes, `0` unfused scalar branches).
//! 2. Parameterized `D = 30` shared deterministic DAG chain (`d_i = log_add_exp(d_{i-1}, d_{i-1})`)
//!    feeding a dynamic `select`: asserts total compiled node/op count scales linearly (`O(D)`),
//!    never exponentially (`O(2^D)`).

use numenomics_model::{Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;
use std::fmt::Write;

#[test]
fn guard_plate_select_512_o1_captures_and_cond_branch_batch_fusion() {
    let src = r"
model plate_select_512[N] {
    x: real[N] ~ normal(0, 2)
    plate i in N {
        potential(x) += select(x[i] > 0.0, x[i], -x[i]) * -0.1
    }
}
";
    let n = 512_usize;
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("plate_select_512")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new().with_dim("N", n);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");

    let cd = post
        .direct_compiled_density()
        .expect("expected direct CompiledDensity");
    let summary = cd.cond_branch_summary();
    assert_eq!(
        summary.batch_count, 1,
        "expected exactly 1 fused CondBranchBatch for N={n}, got {summary:?}"
    );
    assert_eq!(
        summary.max_batch_lanes, n,
        "expected CondBranchBatch to fuse all {n} lanes, got {summary:?}"
    );
    assert_eq!(
        summary.scalar_count, 0,
        "expected 0 unfused scalar CondBranch ops, got {summary:?}"
    );
    assert!(
        summary.max_captured <= 2,
        "CondBranch capture count must be O(1) (<= 2), got {}",
        summary.max_captured
    );

    // Verify numerical parity (value, grad, and exact HVP) on a mixed-sign 512-dim vector.
    let q: Vec<f64> = (0..n)
        .map(|i| {
            let v = 0.2 + 0.005 * f64::from(u32::try_from(i).unwrap_or(0));
            if i % 2 == 0 { v } else { -v }
        })
        .collect();
    let mut ev = post.evaluator();
    let mut grad = vec![0.0; n];
    let Outcome::Finite(lp) = ev.value_grad(&q, &mut grad) else {
        panic!("expected finite value_grad");
    };
    let mut reals = BTreeMap::new();
    reals.insert("x".to_string(), q.clone());
    let data_env = DataEnv::new().with_dim("N", n);
    let Outcome::Finite(ref_lp) = RefInterpreter::new(&model).eval_log_density(
        &data_env,
        &ParamEnv {
            reals,
            discrete: BTreeMap::new(),
        },
    ) else {
        panic!("expected finite ref_lp");
    };
    assert!(
        (lp - ref_lp).abs() < 1e-8 * (1.0 + ref_lp.abs()),
        "lp={lp} vs ref={ref_lp}"
    );
    let v = vec![0.5; n];
    let mut hvp = vec![0.0; n];
    let mut rsc = ReducedScratch::default();
    let Some(Outcome::Finite(hlp)) = post.eval_hvp(&q, &v, &mut hvp, &mut rsc) else {
        panic!("expected exact HVP");
    };
    assert!((hlp - lp).abs() < 1e-8 * (1.0 + lp.abs()));
    // Second derivative of `-0.5 * (x/2)^2 - 0.1 * |x|` away from 0 is `-0.25` everywhere.
    for (i, &hi) in hvp.iter().enumerate() {
        assert!((hi - (-0.25 * 0.5)).abs() < 1e-10, "hvp[{i}]={hi}");
    }
}

fn compile_shared_dag_select(depth: usize) -> (numenomics_model::Model, ReducedPosterior) {
    let mut src = String::from("model dag_select {\n    x: real ~ normal(0, 2)\n    d0 = x\n");
    for i in 1..=depth {
        let _ = writeln!(src, "    d{i} = log_add_exp(d{}, d{})", i - 1, i - 1);
    }
    let _ = writeln!(
        src,
        "    potential(x) += select(x > 0.0, d{depth}, -d{depth}) * -0.05\n}}"
    );
    let reg = ModuleRegistry::new();
    let model = compile_source(&src, &reg, Some("dag_select")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
    (model, post)
}

#[test]
fn guard_shared_dag_chain_d30_into_dynamic_select_scales_linearly() {
    let (_m10, post10) = compile_shared_dag_select(10);
    let (m30, post30) = compile_shared_dag_select(30);

    let cd10 = post10.direct_compiled_density().expect("cd10");
    let cd30 = post30.direct_compiled_density().expect("cd30");
    let sum10 = cd10.cond_branch_summary();
    let sum30 = cd30.cond_branch_summary();

    let total_ops_10 = cd10.stats().operations + sum10.total_branch_operations;
    let total_ops_30 = cd30.stats().operations + sum30.total_branch_operations;

    assert!(
        total_ops_30 <= 4 * total_ops_10 + 64,
        "expected linear O(D) op scaling: D=10 has {total_ops_10} ops, D=30 has {total_ops_30} ops"
    );
    assert!(
        total_ops_30 < 50 * 30,
        "D=30 total ops {total_ops_30} is superlinear (expected << 1500)"
    );
    assert!(
        cd30.program_n_vals() < 50 * 30,
        "D=30 n_vals {} is superlinear",
        cd30.program_n_vals()
    );

    // Check numerical parity with RefInterpreter + exact HVP at x = +0.5 and x = -0.5.
    let mut ev = post30.evaluator();
    let mut rsc = ReducedScratch::default();
    for x in [0.5_f64, -0.5_f64] {
        let mut grad = [0.0];
        let Outcome::Finite(lp) = ev.value_grad(&[x], &mut grad) else {
            panic!("expected finite lp at x={x}");
        };
        let mut reals = BTreeMap::new();
        reals.insert("x".to_string(), vec![x]);
        let Outcome::Finite(ref_lp) = RefInterpreter::new(&m30).eval_log_density(
            &DataEnv::new(),
            &ParamEnv {
                reals,
                discrete: BTreeMap::new(),
            },
        ) else {
            panic!("expected finite ref_lp at x={x}");
        };
        assert!(
            (lp - ref_lp).abs() < 1e-8 * (1.0 + ref_lp.abs()),
            "x={x}: lp={lp} vs ref={ref_lp}"
        );
        let mut hvp = [0.0];
        let Some(Outcome::Finite(hlp)) = post30.eval_hvp(&[x], &[1.0], &mut hvp, &mut rsc) else {
            panic!("expected exact HVP at x={x}");
        };
        assert!((hlp - lp).abs() < 1e-8 * (1.0 + lp.abs()));
        // `d_30(x) = x + 30 * ln(2)` is affine in `x`, so d^2/dx^2 = -0.25 from normal(0, 2).
        assert!((hvp[0] - (-0.25)).abs() < 1e-10, "x={x}: hvp={}", hvp[0]);
    }
}

#[test]
fn regression_repeated_axis_partial_reduce_parity() {
    // Regression for Bug #3: `lower_reduce` in `lower_density.rs` and `runtime/model_graph.rs`
    // previously put `reduce_dims` into a `BTreeSet`, collapsing both axes of `[A, A]` when
    // reducing a single `A` (`sum(log_sum_exp(Sq, A), A)`).
    let src = r"
model rep_reduce[A](Sq: real[A, A]) {
    x: real[A] ~ normal(0, 2)
    col_lse: real[A] = log_sum_exp(Sq, A)
    potential(x) += -0.1 * sum(col_lse + x)
}
";
    // Asymmetric 3x3 matrix so reducing 1 axis vs both axes yields distinct numbers.
    let sq = vec![0.1, 1.4, -0.7, 2.3, -1.1, 0.5, -0.9, 0.8, 1.9];
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("rep_reduce")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new()
        .with_dim("A", 3)
        .with_reals("Sq", sq.clone());
    let data_env = DataEnv::new().with_dim("A", 3).with_reals("Sq", sq);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");

    let q = [0.4, -0.6, 1.1];
    let mut ev = post.evaluator();
    let mut grad = [0.0; 3];
    let Outcome::Finite(lp) = ev.value_grad(&q, &mut grad) else {
        panic!("expected finite lp");
    };
    let mut reals = BTreeMap::new();
    reals.insert("x".to_string(), q.to_vec());
    let Outcome::Finite(ref_lp) = RefInterpreter::new(&model).eval_log_density(
        &data_env,
        &ParamEnv {
            reals,
            discrete: BTreeMap::new(),
        },
    ) else {
        panic!("expected finite ref_lp");
    };
    assert!(
        (lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
        "repeated-axis partial reduce mismatch: compiled={lp} ref={ref_lp}"
    );
    // Also verify ModelGraph lifting succeeds with matching dim.
    let mg = post.build_model_graph(&bound, "test").expect("model_graph");
    assert_eq!(mg.dim, 3);
}

#[test]
fn regression_vector_select_short_circuit_and_dynamic_bool_logic() {
    // Regression for Bug #4:
    // 1. Vector `select(xa > 0, wab + log(xa) + yb, M - log(-xa + 0.01))` must short-circuit
    //    per lane in BOTH `RefInterpreter` and `CompiledDensity` (all-true, all-false, AND mixed!).
    // 2. Dynamic `Param`-stage `&&`, `||`, `!` inside `select` must short-circuit cleanly.
    // 3. Vector `select` whose branch contains `Reduce` over `A` must also stay exact.
    let src = r"
model vec_select_sc[A, B](M: real[A, B], yb: real[B]) {
    xa: real[A] ~ normal(0, 2)
    wab: real[A, B] ~ normal(0, 2)
    x: real ~ normal(0, 2)
    y: real ~ normal(0, 2)
    z = select(xa > 0.0, wab + log(xa) + yb, M - log(-xa + 0.01))
    r = select(xa > 0.0, sum(xa) + xa, -xa)
    b1 = select((x > 0.0) && (y > 0.0), log(x) + log(y), x + y)
    b2 = select(!(x > 0.0), log(-x + 0.01), log(x))
    b3 = select((x > 0.0) || (y > 0.0), softplus(x + y), log(-(x + y) + 0.01))
    potential(xa, wab, x, y) += -0.05 * (sum(z) + sum(r) + b1 + b2 + b3)
}
";
    let m_vals = vec![0.3, -0.4, 0.7, 1.1, -0.2, 0.5];
    let yb_vals = vec![0.2, -0.6];
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("vec_select_sc")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new()
        .with_dim("A", 3)
        .with_dim("B", 2)
        .with_reals("M", m_vals.clone())
        .with_reals("yb", yb_vals.clone());
    let data_env = DataEnv::new()
        .with_dim("A", 3)
        .with_dim("B", 2)
        .with_reals("M", m_vals)
        .with_reals("yb", yb_vals);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");

    // Layout: xa[3], wab[6], x[1], y[1] = 11 coords.
    // Test all-positive xa, all-negative xa, AND mixed-sign xa (where EVERY lane's untaken
    // branch would trigger a log domain fault if evaluated eagerly!).
    let test_points: [[f64; 11]; 3] = [
        [0.4, 0.8, 1.2, 0.1, -0.2, 0.3, -0.1, 0.5, 0.2, 0.6, 0.9],
        [-0.4, -0.8, -1.2, 0.1, -0.2, 0.3, -0.1, 0.5, 0.2, -0.6, -0.9],
        [0.4, -0.8, 1.2, 0.1, -0.2, 0.3, -0.1, 0.5, 0.2, 0.6, -0.9],
    ];
    let mut ev = post.evaluator();
    let mut rsc = ReducedScratch::default();
    let v = [0.3_f64; 11];
    for q in &test_points {
        let mut grad = [0.0; 11];
        let Outcome::Finite(lp) = ev.value_grad(q, &mut grad) else {
            panic!("expected finite compiled lp at q={q:?}");
        };
        let draw = post.reconstruct(q, 0).expect("reconstruct");
        let Outcome::Finite(ref_lp) = RefInterpreter::new(&model).eval_log_density(
            &data_env,
            &ParamEnv {
                reals: draw.values,
                discrete: BTreeMap::new(),
            },
        ) else {
            panic!("expected finite ref_lp at q={q:?}");
        };
        assert!(
            (lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
            "q={q:?}: compiled={lp} vs ref={ref_lp}"
        );
        let mut hvp = [0.0; 11];
        let Some(Outcome::Finite(hlp)) = post.eval_hvp(q, &v, &mut hvp, &mut rsc) else {
            panic!("expected exact HVP at q={q:?}");
        };
        assert!((hlp - lp).abs() < 1e-10 * (1.0 + lp.abs()));
    }
}
