//! Integration and mathematical correctness tests for Paper 07:
//! White-Box Compiler-Pass Reparameterization and Local Flattening for HMC/NUTS.

#![allow(clippy::cast_precision_loss)]

use std::sync::Arc;

use faer::Mat;
use numenomics_algo::compiler_reparam::{
    CompilerReparamConfig, DagNode, DistNode, FlattenedOracle, FlatteningBijection, ModelDag,
    NonCenterRule, ReparamPlan, RidgeEdge, analyze_dag, fit_flattening_bijection,
    run_compiler_reparam_nuts_local, run_compiler_reparam_nuts_parallel,
};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, EvalOutcome, GradEvaluator, LocalOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;

/// Compute `log |det(A)|` for a dense `n x n` row-major matrix via Gaussian elimination with partial pivoting.
fn log_abs_det_dense(mut a: Vec<Vec<f64>>) -> f64 {
    let n = a.len();
    let mut log_det = 0.0_f64;
    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = a[k][k].abs();
        for (i, row) in a.iter().enumerate().skip(k + 1) {
            let v = row[k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = i;
            }
        }
        assert!(max_val > 1e-14, "singular Jacobian matrix at column {k}");
        if pivot_row != k {
            a.swap(k, pivot_row);
        }
        let diag = a[k][k];
        log_det += diag.abs().ln();
        for i in (k + 1)..n {
            let factor = a[i][k] / diag;
            let (top, bot) = a.split_at_mut(i);
            for (a_ij, &a_kj) in bot[0].iter_mut().zip(&top[k]).skip(k + 1) {
                *a_ij -= factor * a_kj;
            }
        }
    }
    log_det
}

/// Build a non-trivial 4D bijection combining ALL three layers:
/// 1. Pass-1 analytical non-centering (`x_2`, `x_3` scale-coupled to `x_0`, `x_3` loc-coupled to `x_1`)
/// 2. Pass-2a quadratic ridge straightening (`x_1 += 0.35 * x_0^2 - 0.2`)
/// 3. Pass-2b dense lower-triangular affine whitening (`w = loc + L * z`)
fn build_full_three_layer_bijection() -> FlatteningBijection {
    let dim = 4;
    let nc_rules = vec![
        NonCenterRule {
            child: 2,
            scale_parent: 0,
            lambda: 0.5,
            beta_shift: -0.15,
            loc_parent: None,
            loc_weight: 0.0,
            loc_offset: 0.25,
        },
        NonCenterRule {
            child: 3,
            scale_parent: 0,
            lambda: 0.85,
            beta_shift: 0.1,
            loc_parent: Some(1),
            loc_weight: 1.2,
            loc_offset: -0.4,
        },
    ];
    let ridge_edges = vec![RidgeEdge {
        parent: 0,
        child: 1,
        quad_coeff: 0.35,
        offset: -0.2,
    }];
    let loc = vec![0.3, -0.7, 0.5, -0.2];
    let mut chol_l = Mat::zeros(dim, dim);
    chol_l[(0, 0)] = 1.4;
    chol_l[(1, 0)] = -0.35;
    chol_l[(1, 1)] = 0.85;
    chol_l[(2, 0)] = 0.2;
    chol_l[(2, 1)] = 0.45;
    chol_l[(2, 2)] = 1.15;
    chol_l[(3, 0)] = -0.15;
    chol_l[(3, 1)] = 0.25;
    chol_l[(3, 2)] = -0.3;
    chol_l[(3, 3)] = 0.95;

    FlatteningBijection::new(dim, nc_rules, ridge_edges, loc, chol_l, true)
        .expect("valid 3-layer bijection")
}

#[test]
fn bijection_exact_invertibility_roundtrip() {
    let bij = build_full_three_layer_bijection();
    let test_points: [[f64; 4]; 3] = [
        [0.4, -1.1, 0.75, -0.6],
        [-1.3, 0.8, -0.25, 1.4],
        [0.0, 0.0, 0.0, 0.0],
    ];

    for z in &test_points {
        let theta = bij.forward(z).expect("forward");
        let z_rec = bij.inverse(&theta).expect("inverse");
        for (i, (&zi, &zri)) in z.iter().zip(z_rec.iter()).enumerate() {
            assert!(
                (zi - zri).abs() < 1e-12,
                "inverse(forward(z))[{i}] mismatch: {zi} vs {zri}"
            );
        }

        let theta_rec = bij.forward(&z_rec).expect("forward roundtrip");
        for (i, (&ti, &tri)) in theta.iter().zip(theta_rec.iter()).enumerate() {
            assert!(
                (ti - tri).abs() < 1e-12,
                "forward(inverse(theta))[{i}] mismatch: {ti} vs {tri}"
            );
        }
    }
}

#[test]
fn bijection_log_abs_det_jacobian_matches_finite_differences() {
    let bij = build_full_three_layer_bijection();
    let z = [0.45, -0.8, 0.65, -0.35];
    let analytic = bij.log_abs_det_jacobian(&z).expect("analytic log_det");

    let dim = bij.dim();
    let eps = 1e-6;
    let mut jac = vec![vec![0.0; dim]; dim];
    for j in 0..dim {
        let mut zp = z;
        let mut zm = z;
        zp[j] += eps;
        zm[j] -= eps;
        let tp = bij.forward(&zp).expect("forward +eps");
        let tm = bij.forward(&zm).expect("forward -eps");
        for i in 0..dim {
            jac[i][j] = (tp[i] - tm[i]) / (2.0 * eps);
        }
    }

    let numeric = log_abs_det_dense(jac);
    assert!(
        (analytic - numeric).abs() < 1e-6,
        "log|det J_T(z)| mismatch: analytic={analytic:.10}, numeric={numeric:.10}"
    );
}

#[test]
fn flattened_oracle_gradient_matches_finite_differences() {
    let funnel = ModelDag::neals_funnel(4);
    let bij = Arc::new(build_full_three_layer_bijection());
    let flat_oracle = FlattenedOracle::new(&funnel, bij).expect("valid flattened oracle");
    let mut eval = flat_oracle.acquire_evaluator().expect("acquire evaluator");

    let z = [0.35, -0.9, 0.55, -0.4];
    let mut grad = vec![0.0; 4];
    let EvalOutcome::Finite(lp0) = eval.log_density_grad(&z, &mut grad).expect("grad eval") else {
        panic!("expected finite log_density_grad");
    };
    assert!(lp0.is_finite());

    let eps = 1e-6;
    for j in 0..4 {
        let mut zp = z;
        let mut zm = z;
        zp[j] += eps;
        zm[j] -= eps;
        let EvalOutcome::Finite(lpp) = eval.log_density(&zp).expect("lp +eps") else {
            panic!("expected finite lp +eps");
        };
        let EvalOutcome::Finite(lpm) = eval.log_density(&zm).expect("lp -eps") else {
            panic!("expected finite lp -eps");
        };
        let fd = (lpp - lpm) / (2.0 * eps);
        assert!(
            (grad[j] - fd).abs() < 1e-6,
            "FlattenedOracle grad[{j}] mismatch: analytic={:.10}, fd={fd:.10}",
            grad[j]
        );
    }

    // Also verify ModelDag::eight_schools and ModelDag::rosenbrock_2d after full fit_flattening_bijection.
    for dag in [ModelDag::eight_schools(), ModelDag::rosenbrock_2d()] {
        let plan = analyze_dag(&dag);
        let cfg = CompilerReparamConfig::default();
        let (fitted_bij, _diag) =
            fit_flattening_bijection(&dag, Some(&plan), &cfg).expect("fit bijection");
        let flat = FlattenedOracle::new(&dag, Arc::new(fitted_bij)).expect("flattened oracle");
        let mut ev = flat.acquire_evaluator().expect("evaluator");
        let dim = dag.dim();
        let z_pt: Vec<f64> = (0..dim)
            .map(|i| 0.25 * ((i as f64) - 0.5 * (dim as f64)) / (dim as f64))
            .collect();
        let mut g_ana = vec![0.0; dim];
        let EvalOutcome::Finite(_) = ev.log_density_grad(&z_pt, &mut g_ana).expect("grad") else {
            panic!("expected finite grad for {}", dag.name());
        };
        for j in 0..dim {
            let mut zp = z_pt.clone();
            let mut zm = z_pt.clone();
            zp[j] += eps;
            zm[j] -= eps;
            let EvalOutcome::Finite(lpp) = ev.log_density(&zp).expect("lp+") else {
                panic!("expected finite lp+");
            };
            let EvalOutcome::Finite(lpm) = ev.log_density(&zm).expect("lp-") else {
                panic!("expected finite lp-");
            };
            let fd = (lpp - lpm) / (2.0 * eps);
            assert!(
                (g_ana[j] - fd).abs() < 1e-6,
                "{}: FlattenedOracle grad[{j}] mismatch: analytic={:.10}, fd={fd:.10}",
                dag.name(),
                g_ana[j]
            );
        }
    }
}

#[test]
fn neals_funnel_10d_auto_detection_zero_divergences_and_accurate_variance() {
    let dag = ModelDag::neals_funnel(10);
    let desc = dag.descriptor();
    assert!(
        desc.capabilities.contains(
            CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD | CapabilitySet::WHITEBOX_DAG
        ),
        "ModelDag must advertise LOG_DENSITY | GRAD | WHITEBOX_DAG"
    );

    let reparam_plan = analyze_dag(&dag);
    assert!(reparam_plan.has_whitebox_structure);
    assert_eq!(reparam_plan.non_center_rules.len(), 9);
    assert_eq!(reparam_plan.scale_anchors.len(), 1);
    assert_eq!(reparam_plan.scale_anchors[0].parent_index, 0);
    assert_eq!(reparam_plan.scale_anchors[0].child_count, 9);

    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(4, 250, 400, 0x0707_1337_CAFE_0001);
    let prepared = plan.prepare(&dag, &device).expect("prepare funnel");
    let config = CompilerReparamConfig::default();

    let result = run_compiler_reparam_nuts_local(prepared, Some(&reparam_plan), &config)
        .expect("reparam NUTS on Neal's funnel 10D");

    // Provenance notes must record compiler reparameterization metadata.
    let notes = &result.provenance().notes;
    assert!(
        notes.iter().any(|n| n == "reparam_nc_rules=9"),
        "expected reparam_nc_rules=9 in notes: {notes:?}"
    );
    assert!(
        notes.iter().any(|n| n == "reparam_aff_active=true"),
        "expected reparam_aff_active=true in notes: {notes:?}"
    );

    let ResultPayload::ChainDraws { data, diagnostics } = result.payload() else {
        panic!("expected ChainDraws payload");
    };

    assert_eq!(
        diagnostics.n_divergent, 0,
        "compiler-reparameterized Neal's funnel 10D should have 0 divergences"
    );

    // True marginal of v = theta[0] is Normal(0, 3^2 = 9).
    let n_total = data.n_draws() * data.n_chains();
    let v_draws = &data.draws_unconstrained()[0..n_total];
    let v_mean: f64 = v_draws.iter().sum::<f64>() / (n_total as f64);
    let v_var: f64 = v_draws
        .iter()
        .map(|&v| (v - v_mean) * (v - v_mean))
        .sum::<f64>()
        / ((n_total - 1) as f64);

    assert!(
        v_mean.abs() < 0.6,
        "Neal's funnel v mean should be near 0.0, got {v_mean:.4}"
    );
    assert!(
        (v_var - 9.0).abs() < 2.2,
        "Neal's funnel v variance should be near 9.0, got {v_var:.4}"
    );
}

#[test]
fn rosenbrock_2d_ridge_straightening_and_recovery() {
    let dag = ModelDag::rosenbrock_2d();
    let reparam_plan = analyze_dag(&dag);
    assert!(reparam_plan.has_whitebox_structure);
    assert_eq!(reparam_plan.ridge_edges.len(), 1);
    assert_eq!(reparam_plan.ridge_edges[0].parent, 0);
    assert_eq!(reparam_plan.ridge_edges[0].child, 1);

    let config = CompilerReparamConfig::default();
    let (_bij, reparam_diag) =
        fit_flattening_bijection(&dag, Some(&reparam_plan), &config).expect("fit rosenbrock");
    assert!(
        reparam_diag.rho_aff < 1e-4,
        "Rosenbrock 2D should flatten to exact N(0, I_2), got rho_aff={}",
        reparam_diag.rho_aff
    );

    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(4, 150, 300, 0x0707_BEEF_0002);
    let prepared = plan.prepare(&dag, &device).expect("prepare rosenbrock");
    let result = run_compiler_reparam_nuts_local(prepared, Some(&reparam_plan), &config)
        .expect("reparam NUTS on Rosenbrock 2D");

    let ResultPayload::ChainDraws { data, diagnostics } = result.payload() else {
        panic!("expected ChainDraws payload");
    };
    assert_eq!(diagnostics.n_divergent, 0);

    let n_total = data.n_draws() * data.n_chains();
    let x0_mean: f64 =
        data.draws_unconstrained()[0..n_total].iter().sum::<f64>() / (n_total as f64);
    let x1_mean: f64 = data.draws_unconstrained()[n_total..2 * n_total]
        .iter()
        .sum::<f64>()
        / (n_total as f64);
    assert!(
        (x0_mean - 1.0).abs() < 0.25,
        "Rosenbrock E[x0] should be near 1.0, got {x0_mean:.4}"
    );
    assert!(
        (x1_mean - 2.0).abs() < 0.5,
        "Rosenbrock E[x1] should be near 2.0, got {x1_mean:.4}"
    );
}

#[test]
fn local_vs_parallel_bit_identical_parity_with_and_without_imh() {
    let dag = ModelDag::neals_funnel(6);
    let reparam_plan = analyze_dag(&dag);
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(4, 80, 100, 0x0707_D00D_F00D_1234);

    for enable_imh in [false, true] {
        let config = CompilerReparamConfig {
            enable_imh_interleave: enable_imh,
            ..CompilerReparamConfig::default()
        };

        let local_run = plan.prepare(&dag, &device).expect("prepare local");
        let par_run = plan
            .prepare_parallel(&dag, &device)
            .expect("prepare parallel");

        let res_local = run_compiler_reparam_nuts_local(local_run, Some(&reparam_plan), &config)
            .expect("local run");
        let res_par = run_compiler_reparam_nuts_parallel(par_run, Some(&reparam_plan), &config)
            .expect("parallel run");

        if enable_imh {
            assert!(
                res_local
                    .provenance()
                    .notes
                    .iter()
                    .any(|n| n.starts_with("reparam_imh_accept_rate=")),
                "expected audited IMH acceptance note when enable_imh_interleave=true"
            );
        }

        let (
            ResultPayload::ChainDraws {
                data: d_loc,
                diagnostics: diag_loc,
            },
            ResultPayload::ChainDraws {
                data: d_par,
                diagnostics: diag_par,
            },
        ) = (res_local.payload(), res_par.payload())
        else {
            panic!("expected ChainDraws payloads");
        };

        assert_eq!(
            d_loc.draws_unconstrained().len(),
            d_par.draws_unconstrained().len()
        );
        for (i, (&a, &b)) in d_loc
            .draws_unconstrained()
            .iter()
            .zip(d_par.draws_unconstrained().iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "enable_imh={enable_imh}: draw bit mismatch at index {i}: {a} vs {b}"
            );
        }
        assert_eq!(diag_loc.n_divergent, diag_par.n_divergent);
        for (i, (&a, &b)) in diag_loc
            .ess_bulk
            .iter()
            .zip(diag_par.ess_bulk.iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "enable_imh={enable_imh}: ess_bulk bit mismatch at param {i}"
            );
        }
    }
}

#[test]
fn analyze_dag_is_node_order_invariant() {
    let forward_dag = ModelDag::neals_funnel(5);
    let mut reversed_nodes: Vec<DagNode> = forward_dag.nodes().to_vec();
    reversed_nodes.reverse();
    let reversed_dag = ModelDag::new(
        "neals_funnel_5d_rev",
        forward_dag.dim(),
        forward_dag.param_names().to_vec(),
        reversed_nodes,
    )
    .expect("valid reversed DAG");

    let plan_fwd = analyze_dag(&forward_dag);
    let plan_rev = analyze_dag(&reversed_dag);
    assert_eq!(plan_fwd, plan_rev);

    // Also verify Eight Schools detects all 8 hierarchical school children with loc_parent = mu (0).
    let schools = ModelDag::eight_schools();
    let schools_plan = analyze_dag(&schools);
    assert_eq!(schools_plan.non_center_rules.len(), 8);
    assert!(
        schools_plan
            .non_center_rules
            .iter()
            .all(|r| r.scale_parent == 1 && r.loc_parent == Some(0))
    );
    // Verify custom LinearGaussianLikelihood node constructs cleanly.
    let reg = ModelDag::new(
        "tiny_linreg",
        2,
        vec!["b0".to_owned(), "b1".to_owned()],
        vec![
            DagNode {
                name: "b0".to_owned(),
                param_index: Some(0),
                dist: DistNode::NormalFixed {
                    loc: 0.0,
                    scale: 2.0,
                },
            },
            DagNode {
                name: "b1".to_owned(),
                param_index: Some(1),
                dist: DistNode::NormalFixed {
                    loc: 0.0,
                    scale: 2.0,
                },
            },
            DagNode {
                name: "y0".to_owned(),
                param_index: None,
                dist: DistNode::LinearGaussianLikelihood {
                    weights: vec![(0, 1.0), (1, 0.5)],
                    offset: 0.0,
                    obs_value: 1.2,
                    obs_scale: 0.5,
                },
            },
        ],
    )
    .expect("valid regression DAG");
    assert_eq!(reg.dim(), 2);
}

#[test]
fn s3_large_finite_log_scale_pullback_succeeds_and_overflow_returns_outside_support() {
    let shift = 350.0_f64;
    let dag = ModelDag::new(
        "shifted_scale_funnel_2d",
        2,
        vec!["v".to_owned(), "x".to_owned()],
        vec![
            DagNode {
                name: "v".to_owned(),
                param_index: Some(0),
                dist: DistNode::NormalFixed {
                    loc: 0.0,
                    scale: 1.0,
                },
            },
            DagNode {
                name: "x".to_owned(),
                param_index: Some(1),
                dist: DistNode::NormalScaleLocation {
                    loc_parent: None,
                    loc_offset: 0.0,
                    scale_parent: 0,
                    alpha: 1.0,
                    beta: shift,
                },
            },
        ],
    )
    .expect("valid shifted scale DAG");

    let plan = ReparamPlan {
        dim: 2,
        non_center_rules: vec![NonCenterRule {
            child: 1,
            scale_parent: 0,
            lambda: 1.0,
            beta_shift: shift,
            loc_parent: None,
            loc_weight: 0.0,
            loc_offset: 0.0,
        }],
        ridge_edges: Vec::new(),
        scale_anchors: Vec::new(),
        has_whitebox_structure: true,
    };
    let bij = Arc::new(
        plan.to_analytical_bijection()
            .expect("valid analytical bijection"),
    );
    let flat = FlattenedOracle::new(&dag, Arc::clone(&bij)).expect("flattened oracle");
    let mut eval = flat.acquire_evaluator().expect("evaluator");

    // At z = [0.0, 1.0], exponent = 350.0 > 300.0, yet exp(350.0) and exp(-350.0) are finite f64.
    let z = [0.0, 1.0];
    let theta = bij.forward(&z).expect("forward");
    assert!(theta.iter().all(|x| x.is_finite()));
    let z_rec = bij.inverse(&theta).expect("inverse");
    assert!((z_rec[0] - z[0]).abs() < 1e-12);
    assert!((z_rec[1] - z[1]).abs() < 1e-12);

    let EvalOutcome::Finite(lp) = eval.log_density(&z).expect("log_density") else {
        panic!("expected Finite log_density at representable log-scale 350.0");
    };
    assert!(lp.is_finite());

    let mut grad = [0.0_f64; 2];
    let EvalOutcome::Finite(lp_g) = eval
        .log_density_grad(&z, &mut grad)
        .expect("log_density_grad")
    else {
        panic!("expected Finite log_density_grad at representable log-scale 350.0");
    };
    assert!((lp - lp_g).abs() < 1e-12);
    // Exact flattened density is N(0, I_2), so grad_z(z) = -z = [0.0, -1.0].
    assert!(
        (grad[0] - 0.0).abs() < 1e-12 && (grad[1] - (-1.0)).abs() < 1e-12,
        "unexpected gradient at log-scale 350: {grad:?}"
    );

    // At z = [400.0, 1.0], exponent = 750.0 overflows f64 exp -> OutsideSupport.
    let z_overflow = [400.0, 1.0];
    assert!(matches!(
        eval.log_density(&z_overflow).expect("overflow log_density"),
        EvalOutcome::OutsideSupport
    ));
    assert!(matches!(
        eval.log_density_grad(&z_overflow, &mut grad)
            .expect("overflow log_density_grad"),
        EvalOutcome::OutsideSupport
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn s4_symmetric_whitening_is_permutation_equivariant() {
    let build_correlated_dag = |perm: [usize; 3]| {
        let mut names = vec![String::new(); 3];
        names[perm[0]] = "a".to_owned();
        names[perm[1]] = "b".to_owned();
        names[perm[2]] = "c".to_owned();
        ModelDag::new(
            "correlated_3d",
            3,
            names,
            vec![
                DagNode {
                    name: "a".to_owned(),
                    param_index: Some(perm[0]),
                    dist: DistNode::NormalFixed {
                        loc: 0.4,
                        scale: 2.0,
                    },
                },
                DagNode {
                    name: "b".to_owned(),
                    param_index: Some(perm[1]),
                    dist: DistNode::NormalFixed {
                        loc: -0.8,
                        scale: 1.5,
                    },
                },
                DagNode {
                    name: "c".to_owned(),
                    param_index: Some(perm[2]),
                    dist: DistNode::NormalFixed {
                        loc: 1.1,
                        scale: 0.9,
                    },
                },
                DagNode {
                    name: "obs1".to_owned(),
                    param_index: None,
                    dist: DistNode::LinearGaussianLikelihood {
                        weights: vec![(perm[0], 2.5), (perm[1], -1.3), (perm[2], 0.7)],
                        offset: 0.1,
                        obs_value: 1.7,
                        obs_scale: 0.25,
                    },
                },
                DagNode {
                    name: "obs2".to_owned(),
                    param_index: None,
                    dist: DistNode::LinearGaussianLikelihood {
                        weights: vec![(perm[0], -0.4), (perm[1], 1.8), (perm[2], 2.1)],
                        offset: -0.2,
                        obs_value: -0.6,
                        obs_scale: 0.35,
                    },
                },
            ],
        )
        .expect("valid correlated 3D DAG")
    };

    let cfg = CompilerReparamConfig::default();
    let model_id = build_correlated_dag([0, 1, 2]);
    let (bij_id, diag_id) = fit_flattening_bijection(&model_id, None, &cfg).expect("fit id");
    assert!(diag_id.affine_active, "expected affine whitening active");

    // Verify symmetry and exact inverse A * A^{-1} = I.
    let a = bij_id.aff_mat();
    let a_inv = bij_id.aff_inv();
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                (a[(i, j)] - a[(j, i)]).abs() < 1e-12,
                "aff_mat not symmetric"
            );
            assert!(
                (a_inv[(i, j)] - a_inv[(j, i)]).abs() < 1e-12,
                "aff_inv not symmetric"
            );
            let mut prod = 0.0;
            for k in 0..3 {
                prod += a[(i, k)] * a_inv[(k, j)];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (prod - expected).abs() < 1e-11,
                "A * A^-1 mismatch at ({i},{j}): {prod} vs {expected}"
            );
        }
    }

    // Permute parameter indices: old i -> new perm[i].
    let perm = [2, 0, 1];
    let model_perm = build_correlated_dag(perm);
    let (bij_perm, diag_perm) =
        fit_flattening_bijection(&model_perm, None, &cfg).expect("fit perm");
    assert!(diag_perm.affine_active);

    for i in 0..3 {
        assert!(
            (bij_perm.loc()[perm[i]] - bij_id.loc()[i]).abs() < 1e-5,
            "loc not permutation-equivariant at {i}"
        );
        for j in 0..3 {
            let lhs = bij_perm.aff_mat()[(perm[i], perm[j])];
            let rhs = bij_id.aff_mat()[(i, j)];
            assert!(
                (lhs - rhs).abs() < 1e-5,
                "aff_mat not permutation-equivariant at ({i},{j}): perm={lhs}, orig={rhs}"
            );
            let lhs_inv = bij_perm.aff_inv()[(perm[i], perm[j])];
            let rhs_inv = bij_id.aff_inv()[(i, j)];
            assert!(
                (lhs_inv - rhs_inv).abs() < 1e-5,
                "aff_inv not permutation-equivariant at ({i},{j}): perm={lhs_inv}, orig={rhs_inv}"
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn s7_invalid_reparam_rule_graphs_rejected_by_constructors_and_plan() {
    let eye3 = {
        let mut m = Mat::zeros(3, 3);
        for i in 0..3 {
            m[(i, i)] = 1.0;
        }
        m
    };

    // 1. Duplicate non-centering child.
    let dup_nc = vec![
        NonCenterRule {
            child: 1,
            scale_parent: 0,
            lambda: 0.5,
            beta_shift: 0.0,
            loc_parent: None,
            loc_weight: 0.0,
            loc_offset: 0.0,
        },
        NonCenterRule {
            child: 1,
            scale_parent: 0,
            lambda: 0.5,
            beta_shift: 0.0,
            loc_parent: None,
            loc_weight: 0.0,
            loc_offset: 0.0,
        },
    ];
    assert!(
        FlatteningBijection::new(
            3,
            dup_nc.clone(),
            Vec::new(),
            vec![0.0; 3],
            eye3.clone(),
            false
        )
        .is_err()
    );
    let dup_plan = ReparamPlan {
        dim: 3,
        non_center_rules: dup_nc,
        ridge_edges: Vec::new(),
        scale_anchors: Vec::new(),
        has_whitebox_structure: true,
    };
    assert!(dup_plan.to_analytical_bijection().is_err());

    // 2. Non-centering child used as scale_parent of another rule.
    let chain_scale_nc = vec![
        NonCenterRule {
            child: 1,
            scale_parent: 0,
            lambda: 0.5,
            beta_shift: 0.0,
            loc_parent: None,
            loc_weight: 0.0,
            loc_offset: 0.0,
        },
        NonCenterRule {
            child: 2,
            scale_parent: 1,
            lambda: 0.5,
            beta_shift: 0.0,
            loc_parent: None,
            loc_weight: 0.0,
            loc_offset: 0.0,
        },
    ];
    assert!(
        FlatteningBijection::new(
            3,
            chain_scale_nc.clone(),
            Vec::new(),
            vec![0.0; 3],
            eye3.clone(),
            false
        )
        .is_err()
    );
    let chain_scale_plan = ReparamPlan {
        dim: 3,
        non_center_rules: chain_scale_nc,
        ridge_edges: Vec::new(),
        scale_anchors: Vec::new(),
        has_whitebox_structure: true,
    };
    assert!(chain_scale_plan.to_analytical_bijection().is_err());

    // 3. Non-centering child used as loc_parent of another rule.
    let chain_loc_nc = vec![
        NonCenterRule {
            child: 1,
            scale_parent: 0,
            lambda: 0.5,
            beta_shift: 0.0,
            loc_parent: None,
            loc_weight: 0.0,
            loc_offset: 0.0,
        },
        NonCenterRule {
            child: 2,
            scale_parent: 0,
            lambda: 0.5,
            beta_shift: 0.0,
            loc_parent: Some(1),
            loc_weight: 1.0,
            loc_offset: 0.0,
        },
    ];
    assert!(
        FlatteningBijection::new(
            3,
            chain_loc_nc.clone(),
            Vec::new(),
            vec![0.0; 3],
            eye3.clone(),
            false
        )
        .is_err()
    );
    let chain_loc_plan = ReparamPlan {
        dim: 3,
        non_center_rules: chain_loc_nc,
        ridge_edges: Vec::new(),
        scale_anchors: Vec::new(),
        has_whitebox_structure: true,
    };
    assert!(chain_loc_plan.to_analytical_bijection().is_err());

    // 4. Duplicate ridge child and ridge child used as ridge parent.
    let dup_ridge = vec![
        RidgeEdge {
            parent: 0,
            child: 1,
            quad_coeff: 0.5,
            offset: 0.0,
        },
        RidgeEdge {
            parent: 2,
            child: 1,
            quad_coeff: 0.2,
            offset: 0.0,
        },
    ];
    assert!(
        FlatteningBijection::new(3, Vec::new(), dup_ridge, vec![0.0; 3], eye3.clone(), false)
            .is_err()
    );

    let chain_ridge = vec![
        RidgeEdge {
            parent: 0,
            child: 1,
            quad_coeff: 0.5,
            offset: 0.0,
        },
        RidgeEdge {
            parent: 1,
            child: 2,
            quad_coeff: 0.2,
            offset: 0.0,
        },
    ];
    assert!(
        FlatteningBijection::new(
            3,
            Vec::new(),
            chain_ridge,
            vec![0.0; 3],
            eye3.clone(),
            false
        )
        .is_err()
    );

    // 5. Non-finite rule parameter rejected.
    let nan_nc = vec![NonCenterRule {
        child: 1,
        scale_parent: 0,
        lambda: f64::NAN,
        beta_shift: 0.0,
        loc_parent: None,
        loc_weight: 0.0,
        loc_offset: 0.0,
    }];
    assert!(FlatteningBijection::new(3, nan_nc, Vec::new(), vec![0.0; 3], eye3, false).is_err());
}

#[test]
#[allow(clippy::too_many_lines)]
fn s3_and_s13_r2_subnormal_scale_at_mean_and_extreme_beta_log_space_prior_fraction() {
    // S3 R2: log_s = -710.0 has overflowing exp(-log_s) = +inf, yet scale = exp(-710) > 0 is
    // positive finite and at theta[child] = mu the residual, log-density, and gradient are finite.
    let dag_subnormal = ModelDag::new(
        "subnormal_scale_funnel",
        2,
        vec!["v".to_owned(), "x".to_owned()],
        vec![
            DagNode {
                name: "v".to_owned(),
                param_index: Some(0),
                dist: DistNode::NormalFixed {
                    loc: 0.0,
                    scale: 1.0,
                },
            },
            DagNode {
                name: "x".to_owned(),
                param_index: Some(1),
                dist: DistNode::NormalScaleLocation {
                    loc_parent: None,
                    loc_offset: 1.5,
                    scale_parent: 0,
                    alpha: 1.0,
                    beta: -710.0,
                },
            },
        ],
    )
    .expect("valid subnormal scale DAG");
    let mut ev = dag_subnormal.acquire_evaluator().expect("evaluator");
    let mut grad = vec![0.0; 2];
    let out_at_mu = ev
        .log_density_grad(&[0.0, 1.5], &mut grad)
        .expect("eval at theta[child] == mu");
    let EvalOutcome::Finite(lp) = out_at_mu else {
        panic!("expected Finite at log_s=-710, theta[child]=mu, got {out_at_mu:?}");
    };
    assert!(lp.is_finite(), "expected finite lp at log_s=-710, x=mu");
    assert!(
        grad.iter().all(|g| g.is_finite()),
        "expected finite grad at log_s=-710, x=mu, got {grad:?}"
    );
    assert!((grad[1]).abs() < 1e-12);
    assert!((grad[0] - (-1.0)).abs() < 1e-12);
    // Off-mean at log_s = -710 genuinely overflows residual -> OutsideSupport.
    assert!(matches!(
        ev.log_density_grad(&[0.0, 2.5], &mut grad).expect("eval"),
        EvalOutcome::OutsideSupport
    ));

    // S13 R2: beta = -400 with standard-normal scale parent and no child observations must
    // compute frac_prior in log space (not inf / inf = NaN) and produce a valid analytical bijection.
    let dag_extreme_beta = ModelDag::new(
        "extreme_beta_funnel",
        2,
        vec!["v".to_owned(), "x".to_owned()],
        vec![
            DagNode {
                name: "v".to_owned(),
                param_index: Some(0),
                dist: DistNode::NormalFixed {
                    loc: 0.0,
                    scale: 1.0,
                },
            },
            DagNode {
                name: "x".to_owned(),
                param_index: Some(1),
                dist: DistNode::NormalScaleLocation {
                    loc_parent: None,
                    loc_offset: 0.0,
                    scale_parent: 0,
                    alpha: 1.0,
                    beta: -400.0,
                },
            },
        ],
    )
    .expect("valid extreme beta DAG");
    let plan = analyze_dag(&dag_extreme_beta);
    assert_eq!(plan.non_center_rules.len(), 1);
    assert!(plan.non_center_rules[0].lambda.is_finite());
    assert!((plan.non_center_rules[0].lambda - 1.0).abs() < 1e-12);
    assert!((plan.non_center_rules[0].beta_shift - (-400.0)).abs() < 1e-12);
    let bij = plan
        .to_analytical_bijection()
        .expect("plan with beta=-400 must construct valid analytical bijection");
    let flattened = FlattenedOracle::new(&dag_extreme_beta, Arc::new(bij)).expect("flattened");
    let mut z_eval = flattened.acquire_evaluator().expect("eval");
    let mut gz = [0.0_f64; 2];
    let res = z_eval
        .log_density_grad(&[0.0, 0.5], &mut gz)
        .expect("flattened eval");
    assert!(matches!(res, EvalOutcome::Finite(lp) if lp.is_finite()));
    assert!(gz.iter().all(|g| g.is_finite()));
}

#[test]
#[allow(clippy::too_many_lines)]
fn s3_and_s13_r3_log_magnitude_extreme_scales_and_log_space_lik_precision() {
    // S3 R3 (1): log_s = -745 with tiny residual diff = f64::from_bits(1) (~4.94e-324):
    // log-magnitude residual avoids subnormal scale quantization shift (~1.03).
    let dag_745 = ModelDag::new(
        "extreme_745",
        2,
        vec!["v".to_owned(), "x".to_owned()],
        vec![
            DagNode {
                name: "v".to_owned(),
                param_index: Some(0),
                dist: DistNode::NormalFixed {
                    loc: 0.0,
                    scale: 1.0,
                },
            },
            DagNode {
                name: "x".to_owned(),
                param_index: Some(1),
                dist: DistNode::NormalScaleLocation {
                    loc_parent: None,
                    loc_offset: 0.0,
                    scale_parent: 0,
                    alpha: 1.0,
                    beta: -745.0,
                },
            },
        ],
    )
    .expect("valid dag_745");
    let mut ev_745 = dag_745.acquire_evaluator().expect("eval 745");
    let tiny = f64::from_bits(1);
    let EvalOutcome::Finite(lp_745) = ev_745.log_density(&[0.0, tiny]).expect("eval 745") else {
        panic!("expected Finite log_density at log_s=-745 with tiny residual");
    };
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let exact_r = (tiny.ln() - (-745.0)).exp();
    let exact_lp = (-half_ln_2pi) + (-half_ln_2pi - (-745.0) - 0.5 * exact_r * exact_r);
    assert!(
        (lp_745 - exact_lp).abs() < 1e-11,
        "expected exact lp={exact_lp}, got {lp_745} (err={})",
        (lp_745 - exact_lp).abs()
    );

    // S3 R3 (2): log_s = -746 at exact mean theta[child] == mu has exact finite lp and grad.
    let dag_746 = ModelDag::new(
        "extreme_746",
        2,
        vec!["v".to_owned(), "x".to_owned()],
        vec![
            DagNode {
                name: "v".to_owned(),
                param_index: Some(0),
                dist: DistNode::NormalFixed {
                    loc: 0.0,
                    scale: 1.0,
                },
            },
            DagNode {
                name: "x".to_owned(),
                param_index: Some(1),
                dist: DistNode::NormalScaleLocation {
                    loc_parent: None,
                    loc_offset: 2.0,
                    scale_parent: 0,
                    alpha: 1.0,
                    beta: -746.0,
                },
            },
        ],
    )
    .expect("valid dag_746");
    let mut ev_746 = dag_746.acquire_evaluator().expect("eval 746");
    let mut grad_746 = [0.0_f64; 2];
    let EvalOutcome::Finite(lp_746) = ev_746
        .log_density_grad(&[0.0, 2.0], &mut grad_746)
        .expect("eval 746 at mean")
    else {
        panic!("expected Finite log_density_grad at log_s=-746, theta[child]==mu");
    };
    assert!((lp_746 - (-2.0 * half_ln_2pi + 746.0)).abs() < 1e-11);
    assert!((grad_746[0] - (-1.0)).abs() < 1e-12);
    assert!(grad_746[1].abs() < 1e-12);

    // S13 R3: beta = -400, c_k = 0, and one observation at obs_scale = exp(-400) => equal
    // prior and likelihood precisions => frac_prior = 0.5 => lambda = 0.5 for alpha = 1.
    let dag_equal_prec = ModelDag::new(
        "equal_extreme_prec",
        2,
        vec!["v".to_owned(), "x".to_owned()],
        vec![
            DagNode {
                name: "v".to_owned(),
                param_index: Some(0),
                dist: DistNode::NormalFixed {
                    loc: 0.0,
                    scale: 1.0,
                },
            },
            DagNode {
                name: "x".to_owned(),
                param_index: Some(1),
                dist: DistNode::NormalScaleLocation {
                    loc_parent: None,
                    loc_offset: 0.0,
                    scale_parent: 0,
                    alpha: 1.0,
                    beta: -400.0,
                },
            },
            DagNode {
                name: "y_obs".to_owned(),
                param_index: None,
                dist: DistNode::NormalObservation {
                    target_node: 1,
                    obs_value: 0.0,
                    obs_scale: (-400.0_f64).exp(),
                },
            },
        ],
    )
    .expect("valid equal_extreme_prec DAG");
    let plan = analyze_dag(&dag_equal_prec);
    assert_eq!(plan.non_center_rules.len(), 1);
    assert!(
        (plan.non_center_rules[0].lambda - 0.5).abs() < 1e-12,
        "expected lambda == 0.5 for equal extreme precisions, got {}",
        plan.non_center_rules[0].lambda
    );

    // S3 R4: log_s = 1e308 with unit residual has finite density AND finite gradient
    // (child derivative underflows cleanly to 0.0 via log_abs_d = -inf).
    let dag_huge_scale = ModelDag::new(
        "huge_pos_log_scale",
        2,
        vec!["v".to_owned(), "x".to_owned()],
        vec![
            DagNode {
                name: "v".to_owned(),
                param_index: Some(0),
                dist: DistNode::NormalFixed {
                    loc: 0.0,
                    scale: 1.0,
                },
            },
            DagNode {
                name: "x".to_owned(),
                param_index: Some(1),
                dist: DistNode::NormalScaleLocation {
                    loc_parent: None,
                    loc_offset: 0.0,
                    scale_parent: 0,
                    alpha: 1.0,
                    beta: 1e308_f64,
                },
            },
        ],
    )
    .expect("valid huge_pos_log_scale DAG");
    let mut ev_huge = dag_huge_scale.acquire_evaluator().expect("eval huge");
    let mut g_huge = [0.0_f64; 2];
    let EvalOutcome::Finite(lp_huge) = ev_huge
        .log_density_grad(&[0.0, 1.0], &mut g_huge)
        .expect("eval huge grad")
    else {
        panic!("expected Finite log_density_grad at log_s = 1e308 with unit residual");
    };
    assert!(lp_huge.is_finite());
    assert!(g_huge.iter().all(|g| g.is_finite()));
    assert!((g_huge[0] - (-1.0)).abs() < 1e-12);
    assert_eq!(g_huge[1], 0.0);
}
