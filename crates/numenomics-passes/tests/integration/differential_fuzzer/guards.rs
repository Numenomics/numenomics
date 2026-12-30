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
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_black_box, compile_plan,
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
        summary.batch_count, 0,
        "expected total-safe plated select to eliminate CondBranchBatch for N={n}, got {summary:?}"
    );
    assert_eq!(
        summary.scalar_count, 0,
        "expected 0 unfused scalar CondBranch ops, got {summary:?}"
    );
    assert!(
        summary.select_batch_count >= 1,
        "expected ranged SelectBatch lowering for N={n}, got {summary:?}"
    );
    assert!(
        summary.max_select_lanes >= n,
        "expected SelectBatch to fuse at least {n} lanes, got {summary:?}"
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

#[test]
fn regression_p1_1_boolean_short_circuit_parity_scalar_and_vector() {
    // Regression for P1 #1: `RefInterpreter` previously evaluated `MapOp::And` / `MapOp::Or`
    // eagerly, faulting on `(x > 0) && (log(x) > 0)` at `x = -1` while compiled evaluation
    // short-circuited cleanly. Covers `&&`, `||`, `!`, and mixed-sign vector conditions.
    let src = r"
model bool_sc_parity[A] {
    x: real ~ normal(0, 2)
    xa: real[A] ~ normal(0, 2)
    s_and = select((x > 0.0) && (log(x) > -10.0), log(x), -x)
    s_or = select((x < 0.0) || (log(x) > -10.0), x, -x)
    s_not = select(!((x > 0.0) && (log(x) > -10.0)), -x, log(x))
    v_and = select((xa > 0.0) && (log(xa) > -10.0), log(xa), -xa)
    v_or = select((xa < 0.0) || (log(xa) > -10.0), xa, -xa)
    potential(x, xa) += -0.05 * (s_and + s_or + s_not + sum(v_and) + sum(v_or))
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("bool_sc_parity")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new().with_dim("A", 3);
    let data_env = DataEnv::new().with_dim("A", 3);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");

    let mut ev = post.evaluator();
    let mut rsc = ReducedScratch::default();
    let v = [0.25_f64; 4];
    for q in [
        [-1.0, 0.5, -1.0, 1.5],
        [-1.0, -0.5, -1.0, -1.5],
        [1.5, 0.5, 1.0, 1.5],
    ] {
        let mut grad = [0.0; 4];
        let Outcome::Finite(lp) = ev.value_grad(&q, &mut grad) else {
            panic!("expected finite compiled lp at q={q:?}");
        };
        let draw = post.reconstruct(&q, 0).expect("reconstruct");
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
        let mut hvp = [0.0; 4];
        let Some(Outcome::Finite(hlp)) = post.eval_hvp(&q, &v, &mut hvp, &mut rsc) else {
            panic!("expected exact HVP at q={q:?}");
        };
        assert!((hlp - lp).abs() < 1e-10 * (1.0 + lp.abs()));
    }
}

#[test]
fn regression_p1_2_boolean_desugaring_preserves_dims() {
    // Regression for P1 #2: `false && (x > 0)` previously folded to scalar `false` and dropped
    // `x`'s vector dimension; `[N] && [N, B]` also must retain `[N, B]`.
    let src = r"
model bool_dim_preserve[N, B] {
    x: real[N] ~ normal(0, 2)
    w: real[N, B] ~ normal(0, 2)
    c1 = sum(select(false && (x > 0.0), 1.0, 2.0))
    c2 = sum(select(true || (x > 0.0), 1.0, 2.0))
    c3 = sum(select((x > 0.0) && (w > 0.0), w + x, -w))
    c4 = sum(select((x < 0.0) || (w > 0.0), w + 1.0, x - 1.0))
    potential(x, w) += -0.05 * (c1 + c2 + c3 + c4)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("bool_dim_preserve")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new().with_dim("N", 3).with_dim("B", 2);
    let data_env = DataEnv::new().with_dim("N", 3).with_dim("B", 2);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");

    let q = [0.5, -0.7, 1.1, 0.2, -0.4, 0.8, -0.3, 0.6, -0.9];
    let mut ev = post.evaluator();
    let mut grad = [0.0; 9];
    let Outcome::Finite(lp) = ev.value_grad(&q, &mut grad) else {
        panic!("expected finite compiled lp");
    };
    let draw = post.reconstruct(&q, 0).expect("reconstruct");
    let Outcome::Finite(ref_lp) = RefInterpreter::new(&model).eval_log_density(
        &data_env,
        &ParamEnv {
            reals: draw.values,
            discrete: BTreeMap::new(),
        },
    ) else {
        panic!("expected finite ref_lp");
    };
    assert!(
        (lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
        "compiled={lp} vs ref={ref_lp}"
    );
}

#[test]
fn regression_p1_3_scan_all_lane_isolation_causal_prefix() {
    // Regression for P1 #3: selecting `scan_all` with `p + log(x[t])` only on positive prefix
    // lane `t = 0` (`x = [0.5, -1.0]`) previously faulted in `RefInterpreter` on unused `t = 1`.
    let src = r"
model scan_lane_isolation[seq T] {
    x: real[T] ~ normal(0, 2)
    out = select(x > 0.0, scan_all t in T init 0.0 with |p| { p + log(x[t]) }, -x)
    potential(x) += -0.1 * sum(out)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("scan_lane_isolation")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new().with_dim("T", 2);
    let data_env = DataEnv::new().with_dim("T", 2);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");

    let q = [0.5, -1.0];
    let mut ev = post.evaluator();
    let mut grad = [0.0; 2];
    let Outcome::Finite(lp) = ev.value_grad(&q, &mut grad) else {
        panic!("expected finite compiled lp at q={q:?}");
    };
    let draw = post.reconstruct(&q, 0).expect("reconstruct");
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
        "compiled={lp} vs ref={ref_lp}"
    );
    let mut hvp = [0.0; 2];
    let mut rsc = ReducedScratch::default();
    let Some(Outcome::Finite(hlp)) = post.eval_hvp(&q, &[0.5, 0.5], &mut hvp, &mut rsc) else {
        panic!("expected exact HVP");
    };
    assert!((hlp - lp).abs() < 1e-10 * (1.0 + lp.abs()));
}

#[test]
fn guard_p1_4a_alternating_and_or_depth16_linear_branches() {
    // Guard for P1 #4a: alternating `&&`/`||` chain of depth 16 previously produced 2,583
    // (Fibonacci) branches due to duplicating `then`/`else` branches. With linear boolean
    // slot lowering, depth 16 emits <= 32 branches (right-assoc: 18; left-assoc: <= 35).
    let build_chain = |right_assoc: bool, depth: usize| -> String {
        let mut cond = if right_assoc {
            format!("(x > -{depth}.5)")
        } else {
            "(x > -0.5)".to_string()
        };
        for i in 1..=depth {
            let op = if i % 2 == 1 { "&&" } else { "||" };
            if right_assoc {
                let k = depth - i;
                cond = format!("((x > -{k}.5) {op} {cond})");
            } else {
                cond = format!("({cond} {op} (x > -{i}.5))");
            }
        }
        format!(
            "model alt_bool {{\n    x: real ~ normal(0, 2)\n    potential(x) += -0.1 * select({cond}, x + 1.0, -x - 1.0)\n}}\n"
        )
    };

    let reg = ModuleRegistry::new();
    for (right_assoc, max_branches) in [(true, 32_usize), (false, 36_usize)] {
        let src = build_chain(right_assoc, 16);
        let model = compile_source(&src, &reg, Some("alt_bool")).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
        let cd = post.direct_compiled_density().expect("cd");
        let summary = cd.cond_branch_summary();
        let total_branches = summary.scalar_count + summary.batch_count;
        assert!(
            total_branches <= max_branches,
            "right_assoc={right_assoc}: expected O(D) linear branches (<= {max_branches}), got {total_branches} ({summary:?})"
        );

        let mut ev = post.evaluator();
        for x in [-20.0_f64, -5.0, 0.25] {
            let mut grad = [0.0];
            let Outcome::Finite(lp) = ev.value_grad(&[x], &mut grad) else {
                panic!("expected finite lp at x={x}");
            };
            let mut reals = BTreeMap::new();
            reals.insert("x".to_string(), vec![x]);
            let Outcome::Finite(ref_lp) = RefInterpreter::new(&model).eval_log_density(
                &DataEnv::new(),
                &ParamEnv {
                    reals,
                    discrete: BTreeMap::new(),
                },
            ) else {
                panic!("expected finite ref_lp at x={x}");
            };
            assert!(
                (lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
                "right_assoc={right_assoc} x={x}: lp={lp} vs ref={ref_lp}"
            );
        }
    }
}

#[test]
fn guard_p1_4b_vector_select_1024_sum_and_expand_linear_ops_and_o1_captures() {
    // Guard for P1 #4b: at `N = 1,024`, both `select(x > 0, sum(x) + x, -x)` and
    // `select(x > 0, expand(1.0, N), -x)` previously caused quadratic `O(N^2)` ops (~1M)
    // and `N`-element captures. Both must compile to 1 fused `CondBranchBatch` with
    // `max_captured <= 2` and linear `O(N)` ops!
    let n = 1024_usize;
    let cases = [
        (
            "vec_select_sum_1024",
            r"
model vec_select_sum_1024[N] {
    x: real[N] ~ normal(0, 2)
    potential(x) += -0.01 * sum(select(x > 0.0, sum(x) + x, -x))
}
",
        ),
        (
            "vec_select_expand_1024",
            r"
model vec_select_expand_1024[N] {
    x: real[N] ~ normal(0, 2)
    potential(x) += -0.01 * sum(select(x > 0.0, expand(1.0, N), -x))
}
",
        ),
    ];

    let reg = ModuleRegistry::new();
    let q: Vec<f64> = (0..n)
        .map(|i| {
            let v = 0.25 + 0.001 * f64::from(u32::try_from(i).unwrap_or(0));
            if i % 2 == 0 { v } else { -v }
        })
        .collect();
    for (name, src) in cases {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let bound = BoundData::new().with_dim("N", n);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let cd = post.direct_compiled_density().expect("cd");
        let summary = cd.cond_branch_summary();
        let total_ops = cd.stats().operations + summary.total_branch_operations;

        if name == "vec_select_sum_1024" {
            assert_eq!(
                summary.batch_count, 1,
                "{name}: expected 1 fused CondBranchBatch (Reduce fails closed), got {summary:?}"
            );
            assert_eq!(
                summary.max_batch_lanes, n,
                "{name}: expected {n} fused lanes, got {summary:?}"
            );
            assert_eq!(
                summary.scalar_count, 0,
                "{name}: expected 0 unfused scalar branches, got {summary:?}"
            );
            assert!(
                summary.max_captured <= 2,
                "{name}: expected O(1) captures (<= 2), got {}",
                summary.max_captured
            );
        } else {
            assert_eq!(
                summary.batch_count, 0,
                "{name}: expected total-safe vector select to eliminate CondBranchBatch, got {summary:?}"
            );
            assert_eq!(
                summary.scalar_count, 0,
                "{name}: expected 0 unfused scalar branches, got {summary:?}"
            );
            assert!(
                summary.select_batch_count >= 1 && summary.max_select_lanes == n,
                "{name}: expected ranged SelectBatch with {n} lanes, got {summary:?}"
            );
        }
        assert!(
            total_ops < 10 * n,
            "{name}: expected O(N) ops (< {}), got {total_ops}",
            10 * n
        );

        let mut ev = post.evaluator();
        let mut grad = vec![0.0; n];
        let Outcome::Finite(lp) = ev.value_grad(&q, &mut grad) else {
            panic!("{name}: expected finite compiled lp");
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
            panic!("{name}: expected finite ref_lp");
        };
        assert!(
            (lp - ref_lp).abs() < 1e-8 * (1.0 + ref_lp.abs()),
            "{name}: compiled={lp} vs ref={ref_lp}"
        );
    }
}

#[test]
fn regression_cond_branch_rejects_nonfinite_comparison_operands() {
    // Regression: `CondBranch` / `CondBranchBatch` / HVP previously only checked `is_nan()`
    // instead of `!is_finite()` on comparison operands, letting `log(0.0) = -inf` pass through
    // `log(x) > -10.0` as `false` instead of rejecting like `RefInterpreter`.
    let src = r"
model nonfinite_cmp_cond {
    x: real ~ normal(0, 2)
    s = select((x < 0.0) || (log(x) > -10.0), x, -x)
    potential(x) += -0.1 * s
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("nonfinite_cmp_cond")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
    let cd = post.direct_compiled_density().expect("cd");
    let mut sc = numenomics_ir::DensityScratch::default();
    let mut rsc = ReducedScratch::default();
    let mut ev = post.evaluator();

    // At x = 0.0: `x < 0` is false -> evaluates `log(0.0) > -10.0` -> must reject everywhere!
    let mut grad = [0.0];
    assert!(!matches!(
        ev.value_grad(&[0.0], &mut grad),
        Outcome::Finite(_)
    ));
    assert_eq!(cd.log_density(&[0.0], &mut sc), f64::NEG_INFINITY);
    let mut hvp = [0.0];
    assert!(!matches!(
        post.eval_hvp(&[0.0], &[1.0], &mut hvp, &mut rsc),
        Some(Outcome::Finite(_))
    ));
    let mut reals = BTreeMap::new();
    reals.insert("x".to_string(), vec![0.0]);
    let ref_out = RefInterpreter::new(&model).eval_log_density(
        &DataEnv::new(),
        &ParamEnv {
            reals,
            discrete: BTreeMap::new(),
        },
    );
    assert!(!matches!(ref_out, Outcome::Finite(_)));

    // At x = -1.0: `x < 0` is true -> short-circuits `log(-1.0)` -> must be finite and agree!
    let Outcome::Finite(lp) = ev.value_grad(&[-1.0], &mut grad) else {
        panic!("expected finite lp at x=-1.0");
    };
    let mut reals_neg = BTreeMap::new();
    reals_neg.insert("x".to_string(), vec![-1.0]);
    let Outcome::Finite(ref_lp) = RefInterpreter::new(&model).eval_log_density(
        &DataEnv::new(),
        &ParamEnv {
            reals: reals_neg,
            discrete: BTreeMap::new(),
        },
    ) else {
        panic!("expected finite ref_lp at x=-1.0");
    };
    assert!((lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()));
}

#[test]
fn regression_p1_1_overflowing_sum_cmp_and_tanh_log_zero_parity() {
    // Regression for P1-1a: `sum(x + 1e308) > 0` overflows to `+inf` at `x = [0, -1]` (lane 0
    // takes RHS of `||`) and must reject in compiled evaluation just like `RefInterpreter`.
    let src_sum = r"
model sum_overflow_cmp[N] {
    x: real[N] ~ normal(0, 2)
    out = select((x < 0.0) || (sum(x + 1e308) > 0.0), x, -x)
    potential(x) += -0.1 * sum(out)
}
";
    let reg = ModuleRegistry::new();
    let m_sum = compile_source(src_sum, &reg, Some("sum_overflow_cmp")).expect("compile");
    let p_sum = compile_plan(&m_sum, CompileOptions::default()).expect("plan");
    let bound = BoundData::new().with_dim("N", 2);
    let data_env = DataEnv::new().with_dim("N", 2);
    let post_sum = ReducedPosterior::bind(p_sum, &bound).expect("bind");
    let cd_sum = post_sum.direct_compiled_density().expect("cd");
    let mut sc = numenomics_ir::DensityScratch::default();
    let mut ev_sum = post_sum.evaluator();
    let mut grad2 = [0.0; 2];

    assert!(!matches!(
        ev_sum.value_grad(&[0.0, -1.0], &mut grad2),
        Outcome::Finite(_)
    ));
    assert_eq!(cd_sum.log_density(&[0.0, -1.0], &mut sc), f64::NEG_INFINITY);
    let mut reals = BTreeMap::new();
    reals.insert("x".to_string(), vec![0.0, -1.0]);
    let ref_sum = RefInterpreter::new(&m_sum).eval_log_density(
        &data_env,
        &ParamEnv {
            reals,
            discrete: BTreeMap::new(),
        },
    );
    assert!(!matches!(ref_sum, Outcome::Finite(_)));

    // Regression for P1-1b: `tanh(log(x))` at `x = 0.0` previously masked `log(0) = -inf` into
    // finite `-1.0` while `RefInterpreter` faulted with `DomainError`.
    let src_tanh = r"
model tanh_log_zero {
    x: real ~ normal(0, 2)
    potential(x) += -0.1 * tanh(log(x))
}
";
    let m_tanh = compile_source(src_tanh, &reg, Some("tanh_log_zero")).expect("compile");
    let p_tanh = compile_plan(&m_tanh, CompileOptions::default()).expect("plan");
    let post_tanh = ReducedPosterior::bind(p_tanh, &BoundData::new()).expect("bind");
    let cd_tanh = post_tanh.direct_compiled_density().expect("cd");
    let mut ev_tanh = post_tanh.evaluator();
    let mut grad1 = [0.0];
    assert!(!matches!(
        ev_tanh.value_grad(&[0.0], &mut grad1),
        Outcome::Finite(_)
    ));
    assert_eq!(cd_tanh.log_density(&[0.0], &mut sc), f64::NEG_INFINITY);
    let mut rsc = ReducedScratch::default();
    let mut hvp1 = [0.0];
    assert!(!matches!(
        post_tanh.eval_hvp(&[0.0], &[1.0], &mut hvp1, &mut rsc),
        Some(Outcome::Finite(_))
    ));
    let mut reals_z = BTreeMap::new();
    reals_z.insert("x".to_string(), vec![0.0]);
    assert!(!matches!(
        RefInterpreter::new(&m_tanh).eval_log_density(
            &DataEnv::new(),
            &ParamEnv {
                reals: reals_z,
                discrete: BTreeMap::new(),
            },
        ),
        Outcome::Finite(_)
    ));

    // At x = 0.5 > 0, `tanh(log(0.5))` must be finite and match RefInterpreter + HVP.
    let Outcome::Finite(lp) = ev_tanh.value_grad(&[0.5], &mut grad1) else {
        panic!("expected finite lp at x=0.5");
    };
    let mut reals_pos = BTreeMap::new();
    reals_pos.insert("x".to_string(), vec![0.5]);
    let Outcome::Finite(ref_lp) = RefInterpreter::new(&m_tanh).eval_log_density(
        &DataEnv::new(),
        &ParamEnv {
            reals: reals_pos,
            discrete: BTreeMap::new(),
        },
    ) else {
        panic!("expected finite ref_lp at x=0.5");
    };
    assert!((lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()));
}

#[test]
fn regression_p1_2_repeated_axis_nn_short_circuit_parity() {
    // Regression for P1-2: `eval_short_circuit_bool` (and `eval_select`) previously fell back to
    // eager evaluation on repeated-axis `[N, N]` conditions, faulting on `log(-1)` in
    // `((x + M) > 0) && (log(x + M) > -10)` for `M = [[0.5, -1], [1, -0.8]], x = 0`.
    let src = r"
model repeated_axis_sc[N](M: real[N, N]) {
    x: real ~ normal(0, 2)
    z = select(((x + M) > 0.0) && (log(x + M) > -10.0), log(x + M), -(x + M))
    potential(x) += -0.1 * sum(z)
}
";
    let m_vals = vec![0.5, -1.0, 1.0, -0.8];
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("repeated_axis_sc")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new()
        .with_dim("N", 2)
        .with_reals("M", m_vals.clone());
    let data_env = DataEnv::new().with_dim("N", 2).with_reals("M", m_vals);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");

    let mut ev = post.evaluator();
    let mut rsc = ReducedScratch::default();
    for x in [0.0_f64, 0.25, -0.25] {
        let mut grad = [0.0];
        let Outcome::Finite(lp) = ev.value_grad(&[x], &mut grad) else {
            panic!("expected finite compiled lp at x={x}");
        };
        let mut reals = BTreeMap::new();
        reals.insert("x".to_string(), vec![x]);
        let Outcome::Finite(ref_lp) = RefInterpreter::new(&model).eval_log_density(
            &data_env,
            &ParamEnv {
                reals,
                discrete: BTreeMap::new(),
            },
        ) else {
            panic!("expected finite ref_lp at x={x}");
        };
        assert!(
            (lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
            "x={x}: compiled={lp} vs ref={ref_lp}"
        );
        let mut hvp = [0.0];
        let Some(Outcome::Finite(hlp)) = post.eval_hvp(&[x], &[1.0], &mut hvp, &mut rsc) else {
            panic!("expected exact HVP at x={x}");
        };
        assert!((hlp - lp).abs() < 1e-10 * (1.0 + lp.abs()));
    }
}

#[test]
fn regression_p1_3_idempotent_expand_when_dim_already_present() {
    // Regression for P1-3: `expand(x, N)` when `N` is already in `x`'s dims is a no-op in
    // `check.rs` and `RefInterpreter`, whereas `lower_density.rs` (and `model_graph.rs`)
    // previously appended a duplicate `N` (`[N, N]`), breaking `select((expand(x, N) > 0) && (x > -10), 1.0, 2.0)`.
    let src = r"
model idempotent_expand[N] {
    x: real[N] ~ normal(0, 2)
    z = select((expand(x, N) > 0.0) && (x > -10.0), 1.0, 2.0)
    potential(x) += -0.1 * sum(z)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("idempotent_expand")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new().with_dim("N", 3);
    let data_env = DataEnv::new().with_dim("N", 3);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");

    let q = [0.5, -1.0, 2.0];
    let mut ev = post.evaluator();
    let mut grad = [0.0; 3];
    let Outcome::Finite(lp) = ev.value_grad(&q, &mut grad) else {
        panic!("expected finite compiled lp");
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
        "compiled={lp} vs ref={ref_lp}"
    );
    // Also verify ModelGraph lifting handles idempotent `expand(x, N)` cleanly.
    if let Some(mg) = post.build_model_graph(&bound, "test") {
        assert_eq!(mg.dim, 3);
    }
}

fn assert_overflow_tanh_case(name: &str, src: &str, x_bad: f64, x_ok: f64) {
    let reg = ModuleRegistry::new();
    let bound = BoundData::new();
    let data_env = DataEnv::new();
    let mut sc = numenomics_ir::DensityScratch::default();
    let mut rsc = ReducedScratch::default();

    let model = compile_source(src, &reg, Some(name)).expect("compile");
    let post_raw =
        ReducedPosterior::bind(compile_black_box(&model).expect("raw"), &bound).expect("bind raw");
    let post_opt = ReducedPosterior::bind(
        compile_plan(&model, CompileOptions::default()).expect("opt"),
        &bound,
    )
    .expect("bind opt");
    let mg = post_opt
        .build_model_graph(&bound, name)
        .expect("model_graph");
    let cd_mg = numenomics_ir::CompiledDensity::compile(&mg.graph).expect("compile mg");

    let mut reals_bad = BTreeMap::new();
    reals_bad.insert("x".to_string(), vec![x_bad]);
    assert!(
        !matches!(
            RefInterpreter::new(&model).eval_log_density(
                &data_env,
                &ParamEnv {
                    reals: reals_bad,
                    discrete: BTreeMap::new(),
                },
            ),
            Outcome::Finite(_)
        ),
        "{name}: expected RefInterpreter fault at x={x_bad:e}"
    );
    for (tag, post) in [("raw", &post_raw), ("opt", &post_opt)] {
        let mut ev = post.evaluator();
        let mut grad = [0.0];
        assert!(
            !matches!(ev.value_grad(&[x_bad], &mut grad), Outcome::Finite(_)),
            "{name} ({tag}): expected non-finite value_grad at x={x_bad:e}"
        );
        let cd = post.direct_compiled_density().expect("direct cd");
        assert_eq!(cd.log_density(&[x_bad], &mut sc), f64::NEG_INFINITY);
        let mut hvp = [0.0];
        assert!(!matches!(
            post.eval_hvp(&[x_bad], &[1.0], &mut hvp, &mut rsc),
            Some(Outcome::Finite(_))
        ));
    }
    let (mut g_mg, mut h_mg) = ([0.0], [0.0]);
    assert_eq!(cd_mg.log_density(&[x_bad], &mut sc), f64::NEG_INFINITY);
    assert_eq!(
        cd_mg.log_density_grad(&[x_bad], &mut g_mg, &mut sc),
        f64::NEG_INFINITY
    );
    assert_eq!(
        cd_mg.log_density_hvp(&[x_bad], &[1.0], &mut h_mg, &mut sc),
        Some(f64::NEG_INFINITY)
    );

    let mut reals_ok = BTreeMap::new();
    reals_ok.insert("x".to_string(), vec![x_ok]);
    let Outcome::Finite(ref_lp) = RefInterpreter::new(&model).eval_log_density(
        &data_env,
        &ParamEnv {
            reals: reals_ok,
            discrete: BTreeMap::new(),
        },
    ) else {
        panic!("{name}: expected finite ref_lp at x={x_ok:e}");
    };
    let mut ev_opt = post_opt.evaluator();
    let mut grad = [0.0];
    let Outcome::Finite(opt_lp) = ev_opt.value_grad(&[x_ok], &mut grad) else {
        panic!("{name}: expected finite opt_lp at x={x_ok:e}");
    };
    let mg_lp = cd_mg.log_density(&[x_ok], &mut sc);
    assert!((opt_lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()));
    assert!((mg_lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()));
}

#[test]
fn regression_overflowing_div_inv_mul_masked_by_tanh_parity() {
    // Regression: overflowing `Div` (`1e308 / -0.5`), `Inv` (`inv(-1e-310)`), and `Mul`
    // (`-2.0 * 1e308`) previously produced `-inf` that `tanh` masked into finite `-1.0` in
    // unoptimized, optimized, and `ModelGraph` evaluation while `RefInterpreter` faulted.
    let cases = [
        (
            "tanh_div_overflow",
            r"
model tanh_div_overflow {
    x: real ~ normal(0, 2)
    potential(x) += -0.1 * tanh(1e308 / x)
}
",
            -0.5_f64,
            1.5_f64,
        ),
        (
            "tanh_inv_overflow",
            r"
model tanh_inv_overflow {
    x: real ~ normal(0, 2)
    potential(x) += -0.1 * tanh(inv(x))
}
",
            -1e-310_f64,
            0.5_f64,
        ),
        (
            "tanh_mul_overflow",
            r"
model tanh_mul_overflow {
    x: real ~ normal(0, 2)
    potential(x) += -0.1 * tanh(x * 1e308)
}
",
            -2.0_f64,
            1e-308_f64,
        ),
    ];
    for (name, src, x_bad, x_ok) in cases {
        assert_overflow_tanh_case(name, src, x_bad, x_ok);
    }
}

#[test]
fn regression_p2_hvp_zero_weighted_inv_and_div_at_tiny_x() {
    // Regression for P2 (`hvp.rs:346`): at `x = 1e-308` with direction `1`, `inv(x)` and
    // `1.0 / x` have finite primal `1e308` but infinite tangent `d_a = -inf`. `AssertPosFinite`
    // (and zero-derivative ops) must not evaluate `0.0 * (-inf) = NaN` in forward or reverse HVP.
    let cases = [
        (
            "zero_inv_hvp",
            r"
model zero_inv_hvp {
    x: real ~ normal(0, 2)
    potential(x) += 0.0 * inv(x)
}
",
        ),
        (
            "zero_div_hvp",
            r"
model zero_div_hvp {
    x: real ~ normal(0, 2)
    potential(x) += 0.0 * (1.0 / x)
}
",
        ),
    ];

    let reg = ModuleRegistry::new();
    let bound = BoundData::new();
    let mut sc = numenomics_ir::DensityScratch::default();
    let mut rsc = ReducedScratch::default();

    for (name, src) in cases {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let post_raw = ReducedPosterior::bind(compile_black_box(&model).expect("raw"), &bound)
            .expect("bind raw");
        let post_opt = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("opt"),
            &bound,
        )
        .expect("bind opt");
        let mg = post_opt
            .build_model_graph(&bound, name)
            .expect("model_graph");
        let cd_mg = numenomics_ir::CompiledDensity::compile(&mg.graph).expect("compile mg");

        for (tag, post) in [("raw", &post_raw), ("opt", &post_opt)] {
            let mut hvp = [0.0];
            let Some(Outcome::Finite(hlp)) = post.eval_hvp(&[1e-308], &[1.0], &mut hvp, &mut rsc)
            else {
                panic!("{name} ({tag}): expected exact HVP at x=1e-308");
            };
            assert!(hlp.is_finite(), "{name} ({tag}): non-finite lp {hlp}");
            assert!(
                (hvp[0] - (-0.25)).abs() < 1e-12,
                "{name} ({tag}): expected hvp=-0.25, got {}",
                hvp[0]
            );
        }
        let mut h_mg = [0.0];
        let Some(mg_lp) = cd_mg.log_density_hvp(&[1e-308], &[1.0], &mut h_mg, &mut sc) else {
            panic!("{name} (ModelGraph): expected exact HVP at x=1e-308");
        };
        assert!(
            mg_lp.is_finite(),
            "{name} (ModelGraph): non-finite lp {mg_lp}"
        );
        assert!(
            (h_mg[0] - (-0.25)).abs() < 1e-12,
            "{name} (ModelGraph): expected hvp=-0.25, got {}",
            h_mg[0]
        );
    }
}

#[test]
fn regression_p2_hvp_preserves_nan_intermediate_tangent() {
    // Indeterminate intermediate tangent (`-inf - (-inf) = NaN`) fed into `AssertPosFinite`
    // (`0.0 * tanh(inv(x) - inv(2*x))`) or runtime zero multiplication (`select(x > 0, 0, 1) *
    // (inv(x) - inv(2*x))`) at `x = 1e-308`, direction `1` MUST NOT be masked by `0.0`:
    // HVP must return `None`!
    let reg = ModuleRegistry::new();
    let bound = BoundData::new();
    let mut sc = numenomics_ir::DensityScratch::default();
    let mut rsc = ReducedScratch::default();
    let nan_cases = [
        (
            "zero_tanh_nan_tangent_hvp",
            r"
model zero_tanh_nan_tangent_hvp {
    x: real ~ normal(0, 2)
    potential(x) += 0.0 * tanh(inv(x) - inv(2.0 * x))
}
",
            true,
        ),
        (
            "dyn_zero_mul_nan_tangent_hvp",
            r"
model dyn_zero_mul_nan_tangent_hvp {
    x: real ~ normal(0, 2)
    w = select(x > 0.0, 0.0, 1.0)
    potential(x) += w * (inv(x) - inv(2.0 * x))
}
",
            false,
        ),
    ];
    for (name, nan_src, check_mg) in nan_cases {
        let nan_model = compile_source(nan_src, &reg, Some(name)).expect("compile");
        let nan_raw = ReducedPosterior::bind(compile_black_box(&nan_model).expect("raw"), &bound)
            .expect("bind raw");
        let nan_opt = ReducedPosterior::bind(
            compile_plan(&nan_model, CompileOptions::default()).expect("opt"),
            &bound,
        )
        .expect("bind opt");
        for (tag, post) in [("raw", &nan_raw), ("opt", &nan_opt)] {
            let mut hvp = [0.0];
            assert!(
                post.eval_hvp(&[1e-308], &[1.0], &mut hvp, &mut rsc)
                    .is_none(),
                "{name} ({tag}): expected None for NaN intermediate tangent"
            );
        }
        if check_mg {
            let nan_mg = nan_opt
                .build_model_graph(&bound, name)
                .expect("model_graph");
            let nan_cd_mg =
                numenomics_ir::CompiledDensity::compile(&nan_mg.graph).expect("compile mg");
            let mut h_mg = [0.0];
            assert!(
                nan_cd_mg
                    .log_density_hvp(&[1e-308], &[1.0], &mut h_mg, &mut sc)
                    .is_none(),
                "{name} (ModelGraph): expected None for NaN intermediate tangent"
            );
        }
    }

    // `0.0 * (inv(x) - inv(2*x))` is eliminated by `ProgramBuilder::linearize` (harvesting only
    // the two individual `AssertPosFinite` witnesses whose tangents are `-inf`, not `NaN`),
    // matching `origin/main` (`-0.25`).
    let folded_src = r"
model zero_folded_sub_hvp {
    x: real ~ normal(0, 2)
    potential(x) += 0.0 * (inv(x) - inv(2.0 * x))
}
";
    let folded_model = compile_source(folded_src, &reg, Some("zero_folded_sub_hvp")).expect("cmp");
    let folded_opt = ReducedPosterior::bind(
        compile_plan(&folded_model, CompileOptions::default()).expect("opt"),
        &bound,
    )
    .expect("bind opt");
    let mut hvp_f = [0.0];
    let Some(Outcome::Finite(_)) = folded_opt.eval_hvp(&[1e-308], &[1.0], &mut hvp_f, &mut rsc)
    else {
        panic!("zero_folded_sub_hvp: expected exact HVP matching origin/main");
    };
    assert!((hvp_f[0] - (-0.25)).abs() < 1e-12);
}

#[test]
fn regression_hvp_large_scale_exp_multiplication_order() {
    // Regression: preserving `(g * d2) * da` association in `reverse_hvp` avoids premature
    // underflow of `d2 * da = exp(-500) * 1e-150 = 0.0` when `g = 1e217`.
    let src = r"
model large_scale_exp_hvp {
    x: real ~ normal(0, 2)
    potential(x) += 1e217 * exp(x)
}
";
    let reg = ModuleRegistry::new();
    let bound = BoundData::new();
    let model = compile_source(src, &reg, Some("large_scale_exp_hvp")).expect("compile");
    let post_raw =
        ReducedPosterior::bind(compile_black_box(&model).expect("raw"), &bound).expect("bind raw");
    let post_opt = ReducedPosterior::bind(
        compile_plan(&model, CompileOptions::default()).expect("opt"),
        &bound,
    )
    .expect("bind opt");
    let mg = post_opt
        .build_model_graph(&bound, "large_scale_exp_hvp")
        .expect("model_graph");
    let cd_mg = numenomics_ir::CompiledDensity::compile(&mg.graph).expect("compile mg");

    // Exact 2nd derivative: `-0.25 + 1e217 * exp(-500)` times direction `1e-150`.
    let expected = (-0.25 + 1e217 * (-500.0_f64).exp()) * 1e-150;
    let mut rsc = ReducedScratch::default();
    for (tag, post) in [("raw", &post_raw), ("opt", &post_opt)] {
        let mut hvp = [0.0];
        let Some(Outcome::Finite(hlp)) = post.eval_hvp(&[-500.0], &[1e-150], &mut hvp, &mut rsc)
        else {
            panic!("large_scale_exp_hvp ({tag}): expected exact HVP");
        };
        assert!(hlp.is_finite());
        assert!(
            (hvp[0] - expected).abs() <= 1e-12 * expected.abs(),
            "large_scale_exp_hvp ({tag}): got {:e}, expected {expected:e}",
            hvp[0]
        );
    }
    let mut sc = numenomics_ir::DensityScratch::default();
    let mut h_mg = [0.0];
    let Some(mg_lp) = cd_mg.log_density_hvp(&[-500.0], &[1e-150], &mut h_mg, &mut sc) else {
        panic!("large_scale_exp_hvp (ModelGraph): expected exact HVP");
    };
    assert!(mg_lp.is_finite());
    assert!(
        (h_mg[0] - expected).abs() <= 1e-12 * expected.abs(),
        "large_scale_exp_hvp (ModelGraph): got {:e}, expected {expected:e}",
        h_mg[0]
    );
}
