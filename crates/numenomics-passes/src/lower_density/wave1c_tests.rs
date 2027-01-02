use super::*;
use crate::plan::{AblatablePass, CompileOptions, compile_plan};
use crate::runtime::ReducedPosterior;
use numenomics_model::{Outcome, Posterior};
use numenomics_syntax::{ModuleRegistry, compile_source};

fn mv_normal_chol_model_and_data(n_obs: usize, dim: usize) -> (Model, BoundData) {
    let src = r"
model plated_mvn[N, D](y: real[N, D]) {
mu: real[D] ~ normal(0, 2)
L: chol_corr[D] ~ lkj_corr_chol(2.0)
plate i in N {
    observe y[i] ~ mv_normal_chol(mu, L)
}
}
";
    let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
    let mut data = BoundData::default();
    data.dim_sizes.insert("N".to_owned(), n_obs);
    data.dim_sizes.insert("D".to_owned(), dim);
    let y: Vec<f64> = (0..n_obs * dim)
        .map(|k| ((k as f64) * 0.37 - 1.1).sin())
        .collect();
    data.reals.insert("y".to_owned(), y);
    (model, data)
}

#[test]
fn batched_mv_normal_chol_matches_unbatched_value_grad_and_hvp_and_rejects_bad_diag() {
    let (model, data) = mv_normal_chol_model_and_data(32, 4);
    let plan_on = compile_plan(&model, CompileOptions::default()).expect("plan on");
    let plan_off = compile_plan(
        &model,
        CompileOptions::default().with_ablated_pass(AblatablePass::BatchedMvNormal),
    )
    .expect("plan off");

    let lowered_on = lower_post_constrained(&plan_on, &data, &BTreeSet::new()).expect("lower on");
    let lowered_off =
        lower_post_constrained(&plan_off, &data, &BTreeSet::new()).expect("lower off");
    let post_on = ReducedPosterior::bind(plan_on, &data).expect("bind on");
    let post_off = ReducedPosterior::bind(plan_off, &data).expect("bind off");
    let mut ev_on = post_on.evaluator();
    let mut ev_off = post_off.evaluator();
    let d = ev_on.dim();
    assert_eq!(d, ev_off.dim());

    let q: Vec<f64> = (0..d).map(|i| -0.4 + 0.13 * (i as f64)).collect();
    let v: Vec<f64> = (0..d).map(|i| 0.3 * ((i as f64) * 0.7).cos()).collect();

    let (mut g_on, mut g_off) = (vec![0.0; d], vec![0.0; d]);
    let lp_on = match ev_on.value_grad(&q, &mut g_on) {
        Outcome::Finite(v) => v,
        other => panic!("expected Finite, got {other:?}"),
    };
    let lp_off = match ev_off.value_grad(&q, &mut g_off) {
        Outcome::Finite(v) => v,
        other => panic!("expected Finite, got {other:?}"),
    };
    assert!(
        (lp_on - lp_off).abs() < 1e-12 * lp_off.abs().max(1.0),
        "lp: on={lp_on} off={lp_off}"
    );
    for i in 0..d {
        assert!(
            (g_on[i] - g_off[i]).abs() < 1e-12 * g_off[i].abs().max(1.0),
            "grad[{i}]: on={} off={}",
            g_on[i],
            g_off[i]
        );
    }

    // Verify batched lowering does not increase scalar IR ops and matches central
    // finite-difference gradients + directional Hessian along `v`.
    assert!(
        lowered_on.compiled.stats().operations <= lowered_off.compiled.stats().operations,
        "batched MvNormalChol should not increase IR ops ({} vs {})",
        lowered_on.compiled.stats().operations,
        lowered_off.compiled.stats().operations
    );
    let eps = 1e-6;
    let qp: Vec<f64> = q.iter().zip(&v).map(|(a, b)| a + eps * b).collect();
    let qm: Vec<f64> = q.iter().zip(&v).map(|(a, b)| a - eps * b).collect();
    let (mut gp_on, mut gm_on, mut gp_off, mut gm_off) =
        (vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d]);
    assert!(matches!(
        ev_on.value_grad(&qp, &mut gp_on),
        Outcome::Finite(_)
    ));
    assert!(matches!(
        ev_on.value_grad(&qm, &mut gm_on),
        Outcome::Finite(_)
    ));
    assert!(matches!(
        ev_off.value_grad(&qp, &mut gp_off),
        Outcome::Finite(_)
    ));
    assert!(matches!(
        ev_off.value_grad(&qm, &mut gm_off),
        Outcome::Finite(_)
    ));
    for i in 0..d {
        let hvp_on = (gp_on[i] - gm_on[i]) / (2.0 * eps);
        let hvp_off = (gp_off[i] - gm_off[i]) / (2.0 * eps);
        assert!(
            (hvp_on - hvp_off).abs() < 1e-6 * hvp_off.abs().max(1.0),
            "fd-hvp[{i}]: on={hvp_on} off={hvp_off}"
        );
    }

    // Adversarial non-positive-diagonal L rejection (tanh(1000) == 1.0 -> L_11 == 0.0!).
    let mut q_underflow = q.clone();
    q_underflow[4] = 1000.0;
    let mut g_bad = vec![0.0; d];
    assert!(
        matches!(
            ev_on.value_grad(&q_underflow, &mut g_bad),
            Outcome::OutsideSupport
        ),
        "batched MvNormalChol MUST reject saturated CholCorr zero diagonal"
    );

    // Adversarial explicit constrained negative/zero diagonal L rejection.
    let bad_src = r"
model bad_chol[N, D](y: real[N, D], L: real[D, D]) {
mu: real[D] ~ normal(0, 2)
plate i in N {
    observe y[i] ~ mv_normal_chol(mu, L)
}
}
";
    let bad_model = compile_source(bad_src, &ModuleRegistry::new(), None).expect("compile");
    let mut bad_data = BoundData::default();
    bad_data.dim_sizes.insert("N".to_owned(), 4);
    bad_data.dim_sizes.insert("D".to_owned(), 2);
    bad_data.reals.insert("y".to_owned(), vec![0.1; 8]);
    bad_data
        .reals
        .insert("L".to_owned(), vec![1.0, 0.0, 0.2, 0.0]); // L[1,1] == 0.0!
    let bad_plan = compile_plan(&bad_model, CompileOptions::default()).expect("plan");
    let bad_post = ReducedPosterior::bind(bad_plan, &bad_data).expect("bind");
    let mut bad_ev = bad_post.evaluator();
    let mut gb = vec![0.0; 2];
    assert!(
        matches!(
            bad_ev.value_grad(&[0.0, 0.0], &mut gb),
            Outcome::OutsideSupport
        ),
        "batched MvNormalChol MUST reject constant L with zero diagonal"
    );
}

#[test]
fn mv_normal_and_chol_reject_non_symmetric_and_upper_triangular_matrices() {
    // P1 #4: Exact Astra counterexample — `N=2, D=2`, observations `[1, 0]`, zero mean,
    // matrix `[[1, 99], [0, 1]]` MUST be rejected in both batched AND unbatched
    // `mv_normal` and `mv_normal_chol` (for both constant data and dynamic parameters).
    for &(dist_name, n_obs, ablate_batched) in &[
        ("mv_normal", 2_usize, false),
        ("mv_normal", 2_usize, true),
        ("mv_normal", 1_usize, false),
        ("mv_normal_chol", 2_usize, false),
        ("mv_normal_chol", 2_usize, true),
        ("mv_normal_chol", 1_usize, false),
    ] {
        let src = format!(
            r"
model bad_mat[N, D](y: real[N, D], M: real[D, D]) {{
mu: real[D] ~ normal(0, 2)
plate i in N {{
    observe y[i] ~ {dist_name}(mu, M)
}}
}}
"
        );
        let model = compile_source(&src, &ModuleRegistry::new(), None).expect("compile");
        let mut data = BoundData::default();
        data.dim_sizes.insert("N".to_owned(), n_obs);
        data.dim_sizes.insert("D".to_owned(), 2);
        let mut y = Vec::with_capacity(n_obs * 2);
        for _ in 0..n_obs {
            y.extend_from_slice(&[1.0, 0.0]);
        }
        data.reals.insert("y".to_owned(), y);
        data.reals.insert("M".to_owned(), vec![1.0, 99.0, 0.0, 1.0]);

        let opts = if ablate_batched {
            CompileOptions::default().with_ablated_pass(AblatablePass::BatchedMvNormal)
        } else {
            CompileOptions::default()
        };
        let plan = compile_plan(&model, opts).expect("plan");
        let post = ReducedPosterior::bind(plan, &data).expect("bind");
        let mut ev = post.evaluator();
        let mut g = vec![0.0; 2];
        assert!(
            matches!(ev.value_grad(&[0.0, 0.0], &mut g), Outcome::OutsideSupport),
            "{dist_name} N={n_obs} ablate_batched={ablate_batched} MUST reject [[1, 99], [0, 1]]"
        );
    }

    // Dynamic parameter matrix `[[1, u], [0, 1]]`: rejected at `u = 99`, accepted at `u = 0`.
    for &(dist_name, ablate_batched) in &[
        ("mv_normal", false),
        ("mv_normal", true),
        ("mv_normal_chol", false),
        ("mv_normal_chol", true),
    ] {
        let src = format!(
            r"
model dyn_mat[N, D](y: real[N, D], mu0: real[D], base: real[D, D], mask: real[D, D]) {{
u: real ~ normal(0, 100)
M: real[D, D] = base + u * mask
plate i in N {{
    observe y[i] ~ {dist_name}(mu0, M)
}}
}}
"
        );
        let model = compile_source(&src, &ModuleRegistry::new(), None).expect("compile");
        let mut data = BoundData::default();
        data.dim_sizes.insert("N".to_owned(), 2);
        data.dim_sizes.insert("D".to_owned(), 2);
        data.reals.insert("y".to_owned(), vec![1.0, 0.0, 1.0, 0.0]);
        data.reals.insert("mu0".to_owned(), vec![0.0, 0.0]);
        data.reals
            .insert("base".to_owned(), vec![1.0, 0.0, 0.0, 1.0]);
        data.reals
            .insert("mask".to_owned(), vec![0.0, 1.0, 0.0, 0.0]);
        let opts = if ablate_batched {
            CompileOptions::default().with_ablated_pass(AblatablePass::BatchedMvNormal)
        } else {
            CompileOptions::default()
        };
        let plan = compile_plan(&model, opts).expect("plan");
        let post = ReducedPosterior::bind(plan, &data).expect("bind");
        let mut ev = post.evaluator();
        let mut g = [0.0];
        assert!(
            matches!(ev.value_grad(&[99.0], &mut g), Outcome::OutsideSupport),
            "dynamic {dist_name} ablate_batched={ablate_batched} MUST reject u=99"
        );
        assert!(
            matches!(ev.value_grad(&[0.0], &mut g), Outcome::Finite(_)),
            "dynamic {dist_name} ablate_batched={ablate_batched} MUST accept u=0"
        );
    }
}

#[test]
fn ablate_pass_threads_into_peeled_and_branch_builders() {
    // P2 #7a: Affine-peeled model (`u = L @ z + b`) MUST respect `--ablate-pass` flags
    // inside `lower_post_constrained_peeled` (reflected in structural fingerprint).
    let peeled_src = r"
model peeled_ablate[K, N](L: real[K, K], b: real[K], y: real[N, K], M: real[K, K]) {
z: real[K] ~ flat()
u: real[K] = L @ z + b
plate i in N {
    observe y[i] ~ mv_normal_chol(u, M)
}
}
";
    let peeled_model = compile_source(peeled_src, &ModuleRegistry::new(), None).expect("compile");
    let mut peeled_data = BoundData::default();
    peeled_data.dim_sizes.insert("K".to_owned(), 2);
    peeled_data.dim_sizes.insert("N".to_owned(), 4);
    peeled_data
        .reals
        .insert("L".to_owned(), vec![1.0, 0.0, 0.3, 1.0]);
    peeled_data.reals.insert("b".to_owned(), vec![0.2, -0.1]);
    peeled_data.reals.insert(
        "y".to_owned(),
        vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.2, 0.0, 0.6],
    );
    peeled_data
        .reals
        .insert("M".to_owned(), vec![1.0, 0.0, 0.2, 0.9]);

    let plan_on = compile_plan(&peeled_model, CompileOptions::default()).expect("plan on");
    let plan_off_hoist = compile_plan(
        &peeled_model,
        CompileOptions::default().with_ablated_pass(AblatablePass::HoistInvDiv),
    )
    .expect("plan off hoist");
    let plan_off_mv = compile_plan(
        &peeled_model,
        CompileOptions::default().with_ablated_pass(AblatablePass::BatchedMvNormal),
    )
    .expect("plan off mv");
    let post_on = ReducedPosterior::bind(plan_on, &peeled_data).expect("bind on");
    let post_off_hoist =
        ReducedPosterior::bind(plan_off_hoist, &peeled_data).expect("bind off hoist");
    let post_off_mv = ReducedPosterior::bind(plan_off_mv, &peeled_data).expect("bind off mv");
    let cd_on = post_on
        .build_model_graph(&peeled_data, "num")
        .expect("mg on")
        .compile_peeled_density()
        .expect("peeled on")
        .expect("peeled on compiles");
    let cd_off_hoist = post_off_hoist
        .build_model_graph(&peeled_data, "num")
        .expect("mg off hoist")
        .compile_peeled_density()
        .expect("peeled off hoist")
        .expect("peeled off hoist compiles");
    let cd_off_mv = post_off_mv
        .build_model_graph(&peeled_data, "num")
        .expect("mg off mv")
        .compile_peeled_density()
        .expect("peeled off mv")
        .expect("peeled off mv compiles");
    assert_ne!(
        cd_on.structural_fingerprint(),
        cd_off_hoist.structural_fingerprint(),
        "lower_post_constrained_peeled must thread HoistInvDiv ablation"
    );
    assert_ne!(
        cd_on.structural_fingerprint(),
        cd_off_mv.structural_fingerprint(),
        "lower_post_constrained_peeled must thread BatchedMvNormal ablation"
    );

    // P2 #7b: Branch builders (`select(...)`) MUST inherit parent `ProgramOptFlags`.
    let branch_src = r"
model branch_ablate[N](y: real[N]) {
mu ~ normal(0, 2)
sigma: positive ~ half_normal(2)
plate i in N {
    observe y[i] ~ normal(select(mu > 0.0, mu / sigma, (mu + 1.0) / sigma), 1.0)
}
}
";
    let branch_model = compile_source(branch_src, &ModuleRegistry::new(), None).expect("compile");
    let mut branch_data = BoundData::default();
    branch_data.dim_sizes.insert("N".to_owned(), 6);
    branch_data
        .reals
        .insert("y".to_owned(), vec![0.1, 0.2, -0.3, 0.4, -0.1, 0.5]);
    let bplan_on = compile_plan(&branch_model, CompileOptions::default()).expect("plan on");
    let bplan_off = compile_plan(
        &branch_model,
        CompileOptions::default().with_ablated_pass(AblatablePass::HoistInvDiv),
    )
    .expect("plan off");
    let lowered_on =
        super::lower_post_constrained(&bplan_on, &branch_data, &std::collections::BTreeSet::new())
            .expect("lower on");
    let lowered_off =
        super::lower_post_constrained(&bplan_off, &branch_data, &std::collections::BTreeSet::new())
            .expect("lower off");
    assert_ne!(
        lowered_on.compiled.structural_fingerprint(),
        lowered_off.compiled.structural_fingerprint(),
        "branch builders must inherit parent ProgramOptFlags"
    );
}

#[test]
fn check_elision_preserves_ieee754_underflow_and_overflow_boundaries() {
    // Soundness trap test: `sigma: positive` (`exp(-1000) == 0.0`) and `p: unit`
    // (`sigmoid(40.0) == 1.0`) MUST STILL be rejected as OutsideSupport with check elision on!
    let src = r"
model boundary_check[N](y: real[N], k: int[N]) {
sigma: positive ~ half_normal(2.0)
p: unit ~ beta(2.0, 2.0)
plate i in N {
    observe y[i] ~ student_t(4.0, 0.0, sigma)
    observe k[i] ~ bernoulli(p)
}
}
";
    let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
    let mut data = BoundData::default();
    data.dim_sizes.insert("N".to_owned(), 100);
    data.reals.insert("y".to_owned(), vec![0.5; 100]);
    data.ints.insert("k".to_owned(), vec![1; 100]);

    let plan_on = compile_plan(&model, CompileOptions::default()).expect("plan on");
    let plan_off = compile_plan(
        &model,
        CompileOptions::default().with_ablated_pass(AblatablePass::CheckElision),
    )
    .expect("plan off");
    let post_on = ReducedPosterior::bind(plan_on, &data).expect("bind on");
    let post_off = ReducedPosterior::bind(plan_off, &data).expect("bind off");
    let mut ev_on = post_on.evaluator();
    let mut ev_off = post_off.evaluator();

    // Interior point: exact value + gradient parity.
    let q = [0.3, -0.4];
    let (mut g_on, mut g_off) = ([0.0; 2], [0.0; 2]);
    let lp_on = match ev_on.value_grad(&q, &mut g_on) {
        Outcome::Finite(v) => v,
        other => panic!("expected Finite, got {other:?}"),
    };
    let lp_off = match ev_off.value_grad(&q, &mut g_off) {
        Outcome::Finite(v) => v,
        other => panic!("expected Finite, got {other:?}"),
    };
    assert!((lp_on - lp_off).abs() < 1e-12 * lp_off.abs().max(1.0));
    for i in 0..2 {
        assert!((g_on[i] - g_off[i]).abs() < 1e-12 * g_off[i].abs().max(1.0));
    }

    // Adversarial IEEE-754 underflow: exp(-1000.0) == 0.0 MUST be rejected!
    let mut g = [0.0; 2];
    assert!(
        matches!(
            ev_on.value_grad(&[-1000.0, 0.0], &mut g),
            Outcome::OutsideSupport
        ),
        "check elision MUST NOT elide exp(-1000) == 0.0 check"
    );
    // Adversarial IEEE-754 saturation: sigmoid(40.0) == 1.0 MUST be rejected!
    assert!(
        matches!(
            ev_on.value_grad(&[0.0, 40.0], &mut g),
            Outcome::OutsideSupport
        ),
        "check elision MUST NOT elide sigmoid(40.0) == 1.0 check"
    );
    // Adversarial IEEE-754 saturation: sigmoid(-1000.0) == 0.0 MUST be rejected!
    assert!(
        matches!(
            ev_on.value_grad(&[0.0, -1000.0], &mut g),
            Outcome::OutsideSupport
        ),
        "check elision MUST NOT elide sigmoid(-1000.0) == 0.0 check"
    );
}

#[test]
#[ignore = "empirical 5-seed ablation for Batched MvNormalChol & Check Elision"]
fn bench_wave1c_mv_normal_and_check_elision_ablation() {
    use std::hint::black_box;
    use std::time::Instant;

    for &(n_obs, dim) in &[(32, 4), (128, 4), (256, 8), (512, 8)] {
        let (model, data) = mv_normal_chol_model_and_data(n_obs, dim);
        let plan_on = compile_plan(&model, CompileOptions::default()).expect("plan on");
        let plan_off = compile_plan(
            &model,
            CompileOptions::default().with_ablated_pass(AblatablePass::BatchedMvNormal),
        )
        .expect("plan off");
        let post_on = ReducedPosterior::bind(plan_on, &data).expect("bind on");
        let post_off = ReducedPosterior::bind(plan_off, &data).expect("bind off");
        let mut ev_on = post_on.evaluator();
        let mut ev_off = post_off.evaluator();
        let d = ev_on.dim();
        let iters = (40_000 / n_obs).max(200);
        let (mut b_ns, mut o_ns) = (Vec::with_capacity(5), Vec::with_capacity(5));
        let mut g = vec![0.0; d];
        for seed in 0..5 {
            let q: Vec<f64> = (0..d)
                .map(|i| -0.3 + 0.05 * f64::from(seed) + 0.07 * (i as f64))
                .collect();
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = black_box(ev_off.value_grad(black_box(&q), black_box(&mut g)));
            }
            b_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                let _ = black_box(ev_on.value_grad(black_box(&q), black_box(&mut g)));
            }
            o_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
        }
        b_ns.sort_by(f64::total_cmp);
        o_ns.sort_by(f64::total_cmp);
        println!(
            "batched_mv_normal N={n_obs:3} D={dim}: base={:8.1}ns  opt={:8.1}ns  speedup={:.2}x",
            b_ns[2],
            o_ns[2],
            b_ns[2] / o_ns[2]
        );
    }

    // Check elision ablation on plated Student-t model.
    for &n_obs in &[128_usize, 512, 2048] {
        let src = r"
model plated_t[N](y: real[N]) {
mu ~ normal(0, 2)
sigma: positive ~ half_normal(2)
nu: lower(2.0) ~ gamma(2.0, 0.1)
plate i in N {
    observe y[i] ~ student_t(nu, mu, sigma)
}
}
";
        let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
        let mut data = BoundData::default();
        data.dim_sizes.insert("N".to_owned(), n_obs);
        data.reals.insert(
            "y".to_owned(),
            (0..n_obs).map(|i| ((i as f64) * 0.23).sin()).collect(),
        );
        let plan_on = compile_plan(&model, CompileOptions::default()).expect("plan on");
        let plan_off = compile_plan(
            &model,
            CompileOptions::default().with_ablated_pass(AblatablePass::CheckElision),
        )
        .expect("plan off");
        let post_on = ReducedPosterior::bind(plan_on, &data).expect("bind on");
        let post_off = ReducedPosterior::bind(plan_off, &data).expect("bind off");
        let mut ev_on = post_on.evaluator();
        let mut ev_off = post_off.evaluator();
        let iters = (100_000 / n_obs).max(200);
        let (mut b_ns, mut o_ns) = (Vec::with_capacity(5), Vec::with_capacity(5));
        let mut g = [0.0; 3];
        for seed in 0..5 {
            let q = [0.1 * f64::from(seed), 0.2, 1.5];
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = black_box(ev_off.value_grad(black_box(&q), black_box(&mut g)));
            }
            b_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                let _ = black_box(ev_on.value_grad(black_box(&q), black_box(&mut g)));
            }
            o_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
        }
        b_ns.sort_by(f64::total_cmp);
        o_ns.sort_by(f64::total_cmp);
        println!(
            "check_elision     N={n_obs:4}    : base={:8.1}ns  opt={:8.1}ns  speedup={:.2}x",
            b_ns[2],
            o_ns[2],
            b_ns[2] / o_ns[2]
        );
    }
}
