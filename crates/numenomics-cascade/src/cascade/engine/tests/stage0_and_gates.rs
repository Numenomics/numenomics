use super::*;

#[test]
fn p0_3_stage0_parity_probe_rejects_perturbation_under_1e8_offset() {
    use numenomics_ir::CompiledDensity;
    use numenomics_ir::graph::{
        Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind,
    };
    use numenomics_ir::schema::{SupportConstraint, VarType};

    let build = |y_shift: f64| {
        let mut g = FactorGraph::new();
        let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
        let sy = g.add_block("sy", pos.clone(), &[], false).unwrap();
        let sw = g.add_block("sw", pos, &[], false).unwrap();
        let w = g.add_block("w", VarType::Continuous, &[5], false).unwrap();
        g.add_factor(
            "sy_p",
            FactorKind::Normal,
            &[g.var(sy, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "sw_p",
            FactorKind::Normal,
            &[g.var(sw, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        for k in 0..5 {
            g.add_factor(
                format!("w_p[{k}]"),
                FactorKind::Normal,
                &[g.var(w, k), Expr::c(0.0), g.var(sw, 0)],
            )
            .unwrap();
        }
        let mut args: Vec<Expr> = (0..5).map(|k| g.var(w, k)).collect();
        args.push(g.var(sy, 0));
        let mut design = vec![0.0; 15 * 5];
        for r in 0..15 {
            design[r * 5 + (r % 5)] = 1.0;
        }
        g.add_factor(
            "y",
            FactorKind::LinearGaussian(Box::new(LinearGaussianSpec {
                y: vec![0.5 + y_shift; 15],
                design,
                n: 15,
                p: 5,
                offset: OffsetKind::None,
                noise: NoiseKind::SharedSigma,
                hoisted: None,
            })),
            &args,
        )
        .unwrap();
        g
    };

    struct OffsetGraphTarget {
        g: FactorGraph,
        offset: f64,
    }
    impl Target for OffsetGraphTarget {
        fn dim(&self) -> usize {
            self.g.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.g.eval_log_density(x).unwrap() + self.offset
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.g.eval_log_density_grad(x, grad).unwrap() + self.offset
        }
    }

    // Oracle and `compiled` correspond to `g_good + 1e8`, while `mg.graph` is `g_bad`
    // (differing by ~5 log-density units on top of the 1e8 offset — which the old
    // `1e-4 * (1 + 1e8) = 10_000` tolerance would have silently accepted!).
    let g_good = build(0.0);
    let g_bad = build(1.0);
    let oracle = OffsetGraphTarget {
        g: g_good.clone(),
        offset: 1.0e8,
    };
    let mut compiled = CompiledTarget::new(&oracle, CompiledDensity::compile(&g_good).unwrap());
    compiled.certify(7).unwrap();
    let mg = ModelGraph::from_factor_graph("test", g_bad);
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 20,
        seed: 7,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let outcome = try_run_stage0_gaussian_collapse(&compiled, &mg, &cfg, Stopwatch::start(), false);
    match outcome {
        Stage0Outcome::Declined {
            spent_evals, notes, ..
        } => {
            assert!(
                spent_evals > 0,
                "parity probes must be accounted in spent_evals"
            );
            assert!(
                notes.iter().any(|n| n.contains("mismatch")),
                "expected mismatch decline note, got {notes:?}"
            );
        }
        Stage0Outcome::Completed(_) => {
            panic!("Stage-0 MUST reject perturbed graph even under 1e8 constant offset!");
        }
    }
}

#[test]
fn p1_9_stage0_backsample_helper_preserves_bounded_coord_bit_exact() {
    use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
    use numenomics_ir::planner::{PlannerConfig, compile};
    use numenomics_ir::schema::{SupportConstraint, VarType};

    let mut g = FactorGraph::new();
    let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
    let unit = VarType::Constrained(SupportConstraint::Bounded { lo: 0.0, hi: 1.0 });
    let sy = g.add_block("sy", pos.clone(), &[], false).unwrap();
    let sw = g.add_block("sw", pos, &[], false).unwrap();
    let p = g.add_block("p", unit, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[5], false).unwrap();
    g.add_factor(
        "sy_p",
        FactorKind::Normal,
        &[g.var(sy, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sw_p",
        FactorKind::Normal,
        &[g.var(sw, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "p_p",
        FactorKind::Beta,
        &[g.var(p, 0), Expr::c(2.0), Expr::c(2.0)],
    )
    .unwrap();
    for k in 0..5 {
        g.add_factor(
            format!("wp[{k}]"),
            FactorKind::Normal,
            &[g.var(w, k), g.var(p, 0), g.var(sw, 0)],
        )
        .unwrap();
        g.add_factor(
            format!("y[{k}]"),
            FactorKind::Normal,
            &[Expr::c(0.3), g.var(w, k), g.var(sy, 0)],
        )
        .unwrap();
    }
    let plan = compile(
        &g,
        &PlannerConfig {
            apply_wall_charts: false,
            hoist_sufficient_statistics: false,
            contract_discrete: false,
            integrate_cutpoints: false,
            eliminate_gaussian: true,
            ..PlannerConfig::default()
        },
    )
    .unwrap();
    let mut rng = sampling::stream(11, PhaseDomain::Production, 0, StreamTag::BackSample, 0);
    let red_theta = [-0.1_f64, 0.2_f64, 35.0_f64];
    let full = back_sample_stage0_draw(&plan, &red_theta, &mut rng)
        .expect("Stage-0 back-sampling must succeed at Bounded unconstrained 35.0");
    assert_eq!(full[2].to_bits(), 35.0_f64.to_bits());
}

#[test]
fn immediate_fail_closed_abort_on_recovery_failure_minimizes_wasted_evals() {
    use std::sync::atomic::{AtomicU64, Ordering};

    // Synthetic target that fails closed (`recovery_failures > 0`) after 40 evaluations.
    // Without immediate abort, `run_cascade_core` would burn full warmup + 4 * 500 draws
    // (> 10,000 evaluations) only to discard them. With `FailClosedTarget` + `EvalBudget::abort`,
    // `run_cascade_core` must stop immediately near the failure threshold while failing closed.
    struct DelayedRecoveryFailureTarget {
        calls: AtomicU64,
        recovery_failures: AtomicU64,
        fail_at: u64,
    }
    impl Target for DelayedRecoveryFailureTarget {
        fn dim(&self) -> usize {
            4
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let c = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
            if c >= self.fail_at {
                self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                return f64::NEG_INFINITY;
            }
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let c = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
            if c >= self.fail_at {
                self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let mut lp = 0.0;
            for (xi, gi) in x.iter().zip(grad.iter_mut()) {
                lp -= 0.5 * xi * xi;
                *gi = -xi;
            }
            lp
        }
    }

    let inner = DelayedRecoveryFailureTarget {
        calls: AtomicU64::new(0),
        recovery_failures: AtomicU64::new(0),
        fail_at: 40,
    };
    let budget = EvalBudget::new(u64::MAX);
    let guarded = FailClosedTarget::new(&inner, &budget, || {
        inner.recovery_failures.load(Ordering::Relaxed) > 0
    });
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 500,
        seed: 42,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let diag = CascadeDiagnostics {
        dim: 4,
        ..CascadeDiagnostics::default()
    };
    let (chains, lw, abstain_reason, _out_diag) =
        run_cascade_core(&guarded, &cfg, &budget, None, Stopwatch::start(), diag).into_tuple();

    assert!(
        budget.is_aborted(),
        "EvalBudget abort latch must be tripped"
    );
    assert!(
        inner.recovery_failures.load(Ordering::Relaxed) > 0,
        "recovery failure must have been observed"
    );
    assert!(
        chains.is_empty(),
        "aborted run must fail closed with empty chains"
    );
    assert!(lw.is_none());
    assert!(
        abstain_reason.is_some(),
        "aborted run must report an abstain reason"
    );
    let total_calls = inner.calls.load(Ordering::Relaxed);
    assert!(
        total_calls <= 60,
        "expected immediate fail-closed abort near fail_at=40 (<= 60 calls), burned {total_calls}"
    );
}

#[test]
fn static_woodbury_vs_pass1_route_gate_respects_n32_and_funnel_coverage() {
    use numenomics_ir::graph::{Expr, FactorGraph};
    use numenomics_ir::model_graph::{CompiledScalarExpr, StructuralFunnelEdge};

    let c_one = CompiledScalarExpr::from_expr(&Expr::c(1.0));
    let c_zero = CompiledScalarExpr::from_expr(&Expr::c(0.0));
    let make_mg = |n_obs: usize,
                   p_dim: usize,
                   cover_all: bool,
                   edge_requires_peel: bool,
                   with_fixed_intercept: bool| {
        let dim = p_dim + 2;
        let elim_coords: Vec<usize> = (0..p_dim).collect();
        let core_coords = vec![p_dim, p_dim + 1];
        let scale_expr = CompiledScalarExpr::from_expr(&Expr::exp(Expr::slot(p_dim)));
        let prior_var_exprs: Vec<CompiledScalarExpr> = (0..p_dim)
            .map(|j| {
                if with_fixed_intercept && j == 0 {
                    c_one.clone()
                } else {
                    scale_expr.clone()
                }
            })
            .collect();
        let block = WoodburyLinearBlock {
            elim_coords,
            core_coords,
            n_obs,
            p_dim,
            design_x: vec![0.1; n_obs * p_dim],
            prior_var_exprs,
            obs_var_exprs: vec![c_one.clone()],
            requires_affine_peel: false,
        };
        let start_edge = usize::from(with_fixed_intercept);
        let end_edge = if cover_all { p_dim } else { p_dim - 1 };
        let funnel_edges: Vec<StructuralFunnelEdge> = (start_edge..end_edge)
            .map(|j| StructuralFunnelEdge {
                child: j,
                parents: vec![p_dim],
                loc_expr: None,
                log_scale_expr: c_zero.clone(),
                requires_affine_peel: edge_requires_peel,
            })
            .collect();
        let mut mg = ModelGraph::from_factor_graph("test", FactorGraph::new());
        mg.dim = dim;
        mg.funnel_edges = funnel_edges;
        mg.woodbury_blocks = vec![block];
        mg
    };

    // N >= 32 with full Pass-1 funnel_edges coverage -> statically prefer Pass-1 (None).
    let mg_n32 = make_mg(32, 120, true, false, false);
    assert!(
        select_woodbury_block(&mg_n32, true, false).is_none(),
        "N=32 with full funnel coverage must defer Woodbury to Pass-1"
    );
    // Horseshoe regime: N=80, P=121 (1 fixed-scale intercept + 120 funnel-covered slopes).
    let mg_hs = make_mg(80, 121, true, false, true);
    assert!(
        select_woodbury_block(&mg_hs, true, false).is_none(),
        "N=80 horseshoe (fixed intercept + 120 funnel-covered slopes) must defer Woodbury to Pass-1"
    );

    // Small N (< 32) -> Woodbury still selected even with full funnel coverage.
    let mg_n31 = make_mg(31, 121, true, false, true);
    assert!(
        select_woodbury_block(&mg_n31, true, false).is_some(),
        "N=31 (< 32) must still select Woodbury"
    );
    let mg_n10 = make_mg(10, 120, true, false, false);
    assert!(
        select_woodbury_block(&mg_n10, true, false).is_some(),
        "N=10 (< 32) must still select Woodbury"
    );

    // N >= 32 with incomplete coverage of scale-varying coordinates -> Woodbury still selected.
    let mg_partial = make_mg(80, 120, false, false, false);
    assert!(
        select_woodbury_block(&mg_partial, true, false).is_some(),
        "partial funnel coverage must still select Woodbury"
    );

    // N >= 32 with Pass-1 funnel disabled -> Woodbury still selected.
    assert!(
        select_woodbury_block(&mg_hs, false, false).is_some(),
        "disabled Pass-1 funnel must still select Woodbury"
    );

    // N >= 32 where funnel edges require affine peel that is unavailable -> Woodbury selected;
    // once peel is available -> deferred to Pass-1.
    let mg_peel_edges = make_mg(80, 121, true, true, true);
    assert!(
        select_woodbury_block(&mg_peel_edges, true, false).is_some(),
        "inactive peel-dependent funnel edges must not suppress Woodbury"
    );
    assert!(
        select_woodbury_block(&mg_peel_edges, true, true).is_none(),
        "active peel-dependent funnel edges must defer N=80 Woodbury to Pass-1"
    );

    // Non-triangular / cyclic funnel_edges that fail `FunnelMap::compile` must NOT skip
    // Woodbury (matching `StructuralPulledTarget`, which drops all edges on compile failure).
    let mut mg_cyclic = make_mg(80, 120, true, false, false);
    mg_cyclic.funnel_edges[0].parents = vec![1];
    mg_cyclic.funnel_edges[0].log_scale_expr = CompiledScalarExpr::from_expr(&Expr::slot(1));
    mg_cyclic.funnel_edges[1].parents = vec![0];
    mg_cyclic.funnel_edges[1].log_scale_expr = CompiledScalarExpr::from_expr(&Expr::slot(0));
    assert!(
        select_woodbury_block(&mg_cyclic, true, false).is_some(),
        "cyclic funnel_edges failing FunnelMap::compile must keep Woodbury eligible"
    );
}

#[test]
fn stage0_all_decline_gates_emit_explicit_reasons() {
    use numenomics_ir::CompiledDensity;
    use numenomics_ir::graph::{Expr, FactorGraph, FactorKind, OpaqueLeafSpec};
    use numenomics_ir::schema::{SupportConstraint, VarType};

    struct GraphTarget(FactorGraph);
    impl Target for GraphTarget {
        fn dim(&self) -> usize {
            self.0.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.0.eval_log_density(x).unwrap()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.0.eval_log_density_grad(x, grad).unwrap()
        }
    }

    let assert_declined_with = |outcome: Stage0Outcome, needle: &str, ctx: &str| match outcome {
        Stage0Outcome::Declined { notes, .. } => {
            assert!(
                !notes.is_empty(),
                "{ctx}: Stage-0 declined silently with empty notes"
            );
            assert!(
                notes.iter().any(|n| n.contains(needle)),
                "{ctx}: expected note containing {needle:?}, got {notes:?}"
            );
        }
        Stage0Outcome::Completed(_) => {
            panic!("{ctx}: expected Stage-0 to decline with {needle:?}, but it completed");
        }
    };

    // Build a valid 6D hierarchical Gaussian graph (dim=6: sigma + 5 Gaussian coords).
    let build_valid_6d = || {
        let mut g = FactorGraph::new();
        let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
        let s = g.add_block("s", pos, &[], false).unwrap();
        let w = g.add_block("w", VarType::Continuous, &[5], false).unwrap();
        g.add_factor("sp", FactorKind::Exponential, &[g.var(s, 0), Expr::c(1.0)])
            .unwrap();
        for k in 0..5 {
            g.add_factor(
                format!("wp[{k}]"),
                FactorKind::Normal,
                &[g.var(w, k), Expr::c(0.0), g.var(s, 0)],
            )
            .unwrap();
            g.add_factor(
                format!("y[{k}]"),
                FactorKind::Normal,
                &[Expr::c(0.2 * k as f64), g.var(w, k), Expr::c(1.0)],
            )
            .unwrap();
        }
        g
    };

    let g6 = build_valid_6d();
    let t6 = GraphTarget(g6.clone());
    let mut c6 = CompiledTarget::new(&t6, CompiledDensity::compile(&g6).unwrap());
    c6.certify(3).unwrap();
    let mg6 = ModelGraph::from_factor_graph("test", g6);
    let base_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 20,
        seed: 3,
        parallel_chains: false,
        ..CascadeConfig::default()
    };

    // 1a. Config gate: enable_whitebox_schur = false
    let mut cfg_no_schur = base_cfg.clone();
    cfg_no_schur.enable_whitebox_schur = false;
    assert_declined_with(
        try_run_stage0_gaussian_collapse(&c6, &mg6, &cfg_no_schur, Stopwatch::start(), false),
        "enable_whitebox_schur is false",
        "enable_whitebox_schur=false",
    );

    // 1b. Config gate: output_contract != IndependentBatch declines on Stage-0 models
    // that are NOT certified 1D collapsed-core squeeze-rejection models (e.g. LogNormal scale
    // prior), while certified 1D collapsed-core models (`g6` with Exponential prior) complete
    // cleanly under IntegralEstimate via SqueezeRejection1D.
    let mut g6_non_squeeze = FactorGraph::new();
    {
        let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
        let s = g6_non_squeeze.add_block("s", pos, &[], false).unwrap();
        let w = g6_non_squeeze
            .add_block("w", VarType::Continuous, &[5], false)
            .unwrap();
        g6_non_squeeze
            .add_factor(
                "sp",
                FactorKind::LogNormal,
                &[g6_non_squeeze.var(s, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        for k in 0..5 {
            g6_non_squeeze
                .add_factor(
                    format!("wp[{k}]"),
                    FactorKind::Normal,
                    &[
                        g6_non_squeeze.var(w, k),
                        Expr::c(0.0),
                        g6_non_squeeze.var(s, 0),
                    ],
                )
                .unwrap();
            g6_non_squeeze
                .add_factor(
                    format!("y[{k}]"),
                    FactorKind::Normal,
                    &[
                        Expr::c(0.2 * k as f64),
                        g6_non_squeeze.var(w, k),
                        Expr::c(1.0),
                    ],
                )
                .unwrap();
        }
    }
    let t6_ns = GraphTarget(g6_non_squeeze.clone());
    let mut c6_ns = CompiledTarget::new(&t6_ns, CompiledDensity::compile(&g6_non_squeeze).unwrap());
    c6_ns.certify(3).unwrap();
    let mg6_ns = ModelGraph::from_factor_graph("test", g6_non_squeeze);
    let mut cfg_contract = base_cfg.clone();
    cfg_contract.output_contract = OutputContract::IntegralEstimate;
    assert_declined_with(
        try_run_stage0_gaussian_collapse(&c6_ns, &mg6_ns, &cfg_contract, Stopwatch::start(), false),
        "output_contract",
        "non-IndependentBatch contract on non-squeeze Stage-0 model",
    );
    // Meanwhile `g6` (Exponential scale prior) is a certified 1D collapsed core and completes
    // cleanly under IntegralEstimate via SqueezeRejection1D!
    match try_run_stage0_gaussian_collapse(&c6, &mg6, &cfg_contract, Stopwatch::start(), false) {
        Stage0Outcome::Completed(out) => {
            assert_eq!(
                out.diagnostics.kernel,
                Some(CascadeKernel::SqueezeRejection1D)
            );
            assert!(out.integral_estimate.is_some());
        }
        Stage0Outcome::Declined { notes, .. } => {
            panic!("expected 1D collapsed-core g6 to complete under IntegralEstimate: {notes:?}")
        }
    }

    // 1c. Config gate: force_kernel is set
    let mut cfg_forced = base_cfg.clone();
    cfg_forced.force_kernel = Some(CascadeKernel::AdaptiveWalnuts);
    assert_declined_with(
        try_run_stage0_gaussian_collapse(&c6, &mg6, &cfg_forced, Stopwatch::start(), false),
        "force_kernel",
        "force_kernel set",
    );

    // 2a. Graph gate: dim < 5
    let mut g_small = FactorGraph::new();
    let x_small = g_small
        .add_block("x", VarType::Continuous, &[3], false)
        .unwrap();
    for k in 0..3 {
        g_small
            .add_factor(
                format!("p[{k}]"),
                FactorKind::StdNormal,
                &[g_small.var(x_small, k)],
            )
            .unwrap();
    }
    let mg_small = ModelGraph::from_factor_graph("test", g_small);
    assert_declined_with(
        try_run_stage0_gaussian_collapse(&c6, &mg_small, &base_cfg, Stopwatch::start(), false),
        "dim=3 < 5",
        "dim < 5",
    );

    // 2b. Graph gate: empty factors
    let mut g_empty = FactorGraph::new();
    g_empty
        .add_block("x", VarType::Continuous, &[6], false)
        .unwrap();
    let mg_empty = ModelGraph::from_factor_graph("test", g_empty);
    assert_declined_with(
        try_run_stage0_gaussian_collapse(&c6, &mg_empty, &base_cfg, Stopwatch::start(), false),
        "graph has no factors",
        "empty factors",
    );

    // 2c. Graph gate: discrete coordinates
    let mut g_disc = build_valid_6d();
    let cat = g_disc
        .add_block("cat", VarType::Categorical { k: 3 }, &[], false)
        .unwrap();
    g_disc
        .add_factor("cat_p", FactorKind::Expression, &[g_disc.var(cat, 0)])
        .unwrap();
    let mg_disc = ModelGraph::from_factor_graph("test", g_disc);
    assert_declined_with(
        try_run_stage0_gaussian_collapse(&c6, &mg_disc, &base_cfg, Stopwatch::start(), false),
        "discrete coordinate(s)",
        "discrete coordinate",
    );

    // 2d. Graph gate: opaque factor present (includes count + first opaque name)
    let mut g_opaque = build_valid_6d();
    g_opaque
        .add_factor(
            "opaque_test",
            FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                name: "custom_unsupported_dist".to_owned(),
                handle: None,
            }),
            &[Expr::Slot(0)],
        )
        .unwrap();
    let mg_opaque = ModelGraph::from_factor_graph("test", g_opaque);
    assert_declined_with(
        try_run_stage0_gaussian_collapse(&c6, &mg_opaque, &base_cfg, Stopwatch::start(), false),
        "custom_unsupported_dist",
        "opaque leaf",
    );

    // 3. Affine peel mismatch gate
    let mut mg_peel = mg6.clone();
    mg_peel.requires_affine_peel = true;
    assert_declined_with(
        try_run_stage0_gaussian_collapse(&c6, &mg_peel, &base_cfg, Stopwatch::start(), false),
        "requires affine peel",
        "affine peel mismatch",
    );

    // 4a. Fully Gaussian model -> red_dim == 0
    let mut g_all_gauss = FactorGraph::new();
    let w_all = g_all_gauss
        .add_block("w", VarType::Continuous, &[6], false)
        .unwrap();
    for k in 0..6 {
        g_all_gauss
            .add_factor(
                format!("p[{k}]"),
                FactorKind::StdNormal,
                &[g_all_gauss.var(w_all, k)],
            )
            .unwrap();
    }
    let mg_all_gauss = ModelGraph::from_factor_graph("test", g_all_gauss);
    assert_declined_with(
        try_run_stage0_gaussian_collapse(&c6, &mg_all_gauss, &base_cfg, Stopwatch::start(), false),
        "reduced dim is 0",
        "fully Gaussian red_dim==0",
    );

    // 4b. Negative control: eliminated dim < 4 (all non-Gaussian Cauchy priors, dim=6 -> elim=0)
    let mut g_cauchy = FactorGraph::new();
    let u = g_cauchy
        .add_block("u", VarType::Continuous, &[6], false)
        .unwrap();
    for k in 0..6 {
        g_cauchy
            .add_factor(
                format!("c[{k}]"),
                FactorKind::Cauchy,
                &[g_cauchy.var(u, k), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
    }
    let mg_cauchy = ModelGraph::from_factor_graph("test", g_cauchy);
    assert_declined_with(
        try_run_stage0_gaussian_collapse(&c6, &mg_cauchy, &base_cfg, Stopwatch::start(), false),
        "eliminated dim 0 < 4",
        "non-Gaussian elim_dim < 4",
    );

    // 5. Missing pre-hoisted fast path (keep-dependent dense 25-clique on eliminated coords:
    //    compiles cleanly with `CompiledDensity`, planner discovers `GaussianMarginal`, but
    //    inconsistent per-coord keep-dependent scales reject `HoistedMultiGroup` and a
    //    25-clique exceeds `DynamicBlockArrowhead`'s `b_j <= 8, H <= 16` bound, so
    //    `fast_path_kind` returns None).
    let mut g_keep_dep = FactorGraph::new();
    let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
    let lam = g_keep_dep.add_block("lam", pos, &[], false).unwrap();
    let z = g_keep_dep
        .add_block("z", VarType::Continuous, &[25], false)
        .unwrap();
    g_keep_dep
        .add_factor(
            "lam_p",
            FactorKind::LogNormal,
            &[g_keep_dep.var(lam, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    for k in 0..25 {
        g_keep_dep
            .add_factor(
                format!("zp[{k}]"),
                FactorKind::StdNormal,
                &[g_keep_dep.var(z, k)],
            )
            .unwrap();
    }
    let mut lin1 = g_keep_dep.var(lam, 0) * g_keep_dep.var(z, 0);
    let mut lin2 = g_keep_dep.var(z, 0);
    for k in 1..25 {
        lin1 = lin1 + g_keep_dep.var(z, k);
        lin2 = lin2 + g_keep_dep.var(lam, 0) * g_keep_dep.var(z, k);
    }
    g_keep_dep
        .add_factor(
            "y1",
            FactorKind::Normal,
            &[Expr::c(0.5), lin1, Expr::c(1.0)],
        )
        .unwrap();
    g_keep_dep
        .add_factor(
            "y2",
            FactorKind::Normal,
            &[Expr::c(-0.3), lin2, Expr::c(1.0)],
        )
        .unwrap();
    let mg_keep_dep = ModelGraph::from_factor_graph("test", g_keep_dep);
    let t_keep = GraphTarget(mg_keep_dep.graph.clone());
    let mut c_keep = CompiledTarget::new(
        &t_keep,
        CompiledDensity::compile(&mg_keep_dep.graph).unwrap(),
    );
    c_keep.certify(3).unwrap();
    assert_declined_with(
        try_run_stage0_gaussian_collapse(
            &c_keep,
            &mg_keep_dep,
            &base_cfg,
            Stopwatch::start(),
            false,
        ),
        "has no pre-hoisted fast path",
        "keep-dependent design missing fast path",
    );

    // 6. End-to-end check: run_cascade_with_model surfaces Stage-0 decline reason in
    //    `out.diagnostics.notes` on a negative-control model.
    let e2e_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 20,
        max_evals: 20_000,
        seed: 5,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade_with_model(&t_keep, Some(&mg_keep_dep), &e2e_cfg);
    assert!(
        out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("Stage-0 declined:") && n.contains("has no pre-hoisted fast path")),
        "expected Stage-0 decline reason in diagnostics.notes, got {:?}",
        out.diagnostics.notes
    );
}

#[test]
fn symmetry_spread_repulls_frozen_z_chains_with_exact_roundtrip() {
    use numenomics_core::special::HALF_LN_2PI;

    struct SymmetricNealFunnel10D;
    impl Target for SymmetricNealFunnel10D {
        fn dim(&self) -> usize {
            10
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let v = x[0];
            let lp_v = -HALF_LN_2PI - 3.0_f64.ln() - 0.5 * (v / 3.0).powi(2);
            let inv_var = (-v).exp();
            let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
            let lp_x = -9.0 * HALF_LN_2PI - 4.5 * v - 0.5 * sq * inv_var;
            lp_v + lp_x
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let v = x[0];
            let inv_var = (-v).exp();
            let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
            grad[0] = -v / 9.0 - 4.5 + 0.5 * sq * inv_var;
            for j in 1..10 {
                grad[j] = -x[j] * inv_var;
            }
            self.log_density(x)
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Exact
        }
    }

    let target = SymmetricNealFunnel10D;
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 80,
        seed: 11,
        parallel_chains: true,
        enable_symmetry: true,
        output_contract: OutputContract::IntegralEstimate,
        ..CascadeConfig::default()
    };
    let budget = EvalBudget::new(u64::MAX);
    let diag = CascadeDiagnostics {
        dim: target.dim(),
        output_contract: cfg.output_contract,
        requested_draws_per_chain: cfg.draws_per_chain,
        ..CascadeDiagnostics::default()
    };
    let core = run_cascade_core(&target, &cfg, &budget, None, Stopwatch::start(), diag);
    assert!(
        core.abstain_reason.is_none(),
        "abstained: {:?}",
        core.abstain_reason
    );
    assert!(
        core.diagnostics.symmetry_spread,
        "expected CoordinateSymmetry::spread to fire on symmetric 10D Neal funnel"
    );
    let tf = core
        .frozen_transport
        .as_ref()
        .expect("expected active frozen transport on 10D Neal funnel");
    assert!(!tf.is_identity());
    let z_coords = core
        .frozen_z_chains
        .as_ref()
        .expect("expected T^-1 re-pulled frozen_z_chains after symmetry spread");
    assert_eq!(z_coords.transport_id(), Some(tf.transport_id()));
    assert_eq!(z_coords.as_chains().len(), core.chains.len());

    // Verify every spread x-draw matches T(z) to numerical precision.
    let mut max_rel_err = 0.0_f64;
    for (x_ch, z_ch) in core.chains.iter().zip(z_coords.as_chains()) {
        assert_eq!(x_ch.len(), z_ch.len());
        for (x, z) in x_ch.iter().zip(z_ch) {
            let x_hat = tf.push_forward_draw(z);
            for (&xi, &xhi) in x.iter().zip(&x_hat) {
                let rel = (xhi - xi).abs() / (1.0 + xi.abs());
                max_rel_err = max_rel_err.max(rel);
            }
        }
    }
    assert!(
        max_rel_err < 1e-9,
        "symmetry-spread T^-1 re-pull mismatch: max_rel_err={max_rel_err:.3e}"
    );
}

#[test]
fn symmetric_bimodal_2d_admits_frozen_student_imh_with_unbiased_moments() {
    // M1_exact_bimodal_2d: 0.5 N((-3.5, -3.5), I_2) + 0.5 N((+3.5, +3.5), I_2).
    // CoordinateSymmetry folds both modes into a single orbit representative; FrozenStudentImh
    // must unfold the symmetric orbit before checking `valid.len() >= 2` and sample both modes
    // with exact unbiased moments (`E[x_j] = 0`, `Var(x_j) = 3.5^2 + 1 = 13.25`).
    let mu = 3.5_f64;
    let target = crate::target::FnTarget::new(
        2,
        move |x: &[f64]| {
            let d1 = -0.5 * ((x[0] - mu).powi(2) + (x[1] - mu).powi(2));
            let d2 = -0.5 * ((x[0] + mu).powi(2) + (x[1] + mu).powi(2));
            let m = d1.max(d2);
            m + ((d1 - m).exp() + (d2 - m).exp()).ln() - core::f64::consts::LN_2
        },
        move |x: &[f64], g: &mut [f64]| {
            let d1 = -0.5 * ((x[0] - mu).powi(2) + (x[1] - mu).powi(2));
            let d2 = -0.5 * ((x[0] + mu).powi(2) + (x[1] + mu).powi(2));
            let m = d1.max(d2);
            let e1 = (d1 - m).exp();
            let e2 = (d2 - m).exp();
            let s = e1 + e2;
            let w1 = e1 / s;
            let w2 = e2 / s;
            g[0] = -w1 * (x[0] - mu) - w2 * (x[0] + mu);
            g[1] = -w1 * (x[1] - mu) - w2 * (x[1] + mu);
            m + s.ln() - core::f64::consts::LN_2
        },
    );
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 500,
        seed: 101,
        parallel_chains: true,
        enable_symmetry: true,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(
        !out.abstained,
        "symmetric bimodal 2D abstained: {:?}",
        out.abstain_reason
    );
    assert_eq!(
        out.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh),
        "expected FrozenStudentImh on symmetric bimodal 2D, got {:?} (notes: {:?})",
        out.diagnostics.kernel,
        out.diagnostics.notes
    );
    let all_x0: Vec<f64> = out
        .chains
        .iter()
        .flat_map(|ch| ch.iter().map(|x| x[0]))
        .collect();
    let n = all_x0.len() as f64;
    let mean0 = all_x0.iter().sum::<f64>() / n;
    let var0 = all_x0.iter().map(|v| (v - mean0).powi(2)).sum::<f64>() / n;
    let pos_frac = all_x0.iter().filter(|&&v| v > 0.0).count() as f64 / n;
    assert!(mean0.abs() < 0.35, "mean0={mean0} far from 0");
    assert!((var0 - 13.25).abs() < 1.2, "var0={var0} far from 13.25");
    assert!(
        (pos_frac - 0.5).abs() < 0.06,
        "pos_frac={pos_frac} far from 0.5"
    );
}

#[test]
fn stage0_reduced_target_gwide_standardized_residual_parity_and_invalid_sigma() {
    use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
    use numenomics_ir::planner::{PlannerConfig, compile as plan_compile};
    use numenomics_ir::schema::VarType;

    // End-to-end Stage0ReducedTarget regression for Astra Medium Final Gate Shard 1 P1:
    // verifies exact value and gradient parity against the reference FactorGraph across
    // overflow (`1e154`, `1.4e154`, `1e200`) and underflow (`1e-200`) scales, plus
    // fail-closed `-inf` rejection on invalid `sigma` (`<= 0`, `NaN`, `+inf`).
    let cases: &[(f64, f64, &str)] = &[
        (2e154, 1e154, "astra_1e154"),
        (2.8e154, 1.4e154, "overflow_1_4e154"),
        (2e200, 1e200, "overflow_1e200"),
        (2e-200, 1e-200, "underflow_1e_200"),
    ];

    for &(y_wide, sigma0, label) in cases {
        let mut fg = FactorGraph::new();
        fg.add_block("b", VarType::Continuous, &[5], false).unwrap();
        fg.add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        fg.add_block("z", VarType::Continuous, &[], false).unwrap();
        for i in 0..5 {
            fg.add_factor(
                format!("b_prior_{i}"),
                FactorKind::StdNormal,
                &[Expr::slot(i)],
            )
            .unwrap();
            fg.add_factor(
                format!("bern_{i}"),
                FactorKind::BernoulliLogit { y: true },
                &[Expr::slot(i)],
            )
            .unwrap();
        }
        fg.add_factor(
            "log_sigma_prior",
            FactorKind::Normal,
            &[Expr::slot(5), Expr::c(sigma0.ln()), Expr::c(1.0)],
        )
        .unwrap();
        fg.add_factor("z_prior", FactorKind::StdNormal, &[Expr::slot(6)])
            .unwrap();
        let sigma = Expr::slot(5).exp();
        let sum_b = Expr::slot(0) + Expr::slot(1) + Expr::slot(2) + Expr::slot(3) + Expr::slot(4);
        fg.add_factor(
            "obs_wide",
            FactorKind::Normal,
            &[Expr::c(y_wide), sum_b, sigma.clone()],
        )
        .unwrap();
        fg.add_factor(
            "obs_b0",
            FactorKind::Normal,
            &[Expr::c(0.0), Expr::slot(0), sigma.clone()],
        )
        .unwrap();
        fg.add_factor(
            "obs_z",
            FactorKind::Normal,
            &[Expr::c(0.0), Expr::slot(6), sigma],
        )
        .unwrap();

        let plan = plan_compile(&fg, &PlannerConfig::default()).expect("stage0 plan");
        let red = plan.reduced();
        assert_eq!(red.dim(), 6, "{label}: expected 6 remaining coords");
        let target = Stage0ReducedTarget::new(red);
        assert!(
            target.compiled_non_gm.is_some(),
            "{label}: expected compiled Stage-0 non-GM fast path"
        );

        let theta = [0.0, 0.0, 0.0, 0.0, 0.0, sigma0.ln()];
        let mut g_ref = [0.0; 6];
        let lp_ref = red.eval_log_density_grad(&theta, &mut g_ref).expect("ref");

        let lp_val = target.log_density(&theta);
        let mut g_got = [f64::NAN; 6];
        let lp_grad = target.log_density_grad(&theta, &mut g_got);

        assert!(
            lp_val.is_finite() && lp_grad.is_finite(),
            "{label}: Stage0ReducedTarget returned non-finite ({lp_val}, {lp_grad})"
        );
        assert!(
            (lp_val - lp_ref).abs() <= 1e-11 * lp_ref.abs().max(1.0),
            "{label}: log_density mismatch got={lp_val} vs ref={lp_ref}"
        );
        assert!(
            (lp_grad - lp_ref).abs() <= 1e-11 * lp_ref.abs().max(1.0),
            "{label}: log_density_grad lp mismatch got={lp_grad} vs ref={lp_ref}"
        );
        for j in 0..6 {
            let scale = g_ref[j].abs().max(1.0);
            assert!(
                (g_got[j] - g_ref[j]).abs() <= 1e-10 * scale,
                "{label}: grad[{j}] mismatch got={:e} vs ref={:e}",
                g_got[j],
                g_ref[j]
            );
        }
        if label == "astra_1e154" {
            assert!(
                (lp_grad - (-1_077.530_495_664_890_9)).abs() < 1e-9,
                "astra_1e154 lp={lp_grad}"
            );
            for (j, &gj) in g_got[..5].iter().enumerate() {
                assert!((gj - 0.5).abs() < 1e-12, "astra_1e154 grad[{j}]={gj}");
            }
            assert!(
                (g_got[5] - 1.0).abs() < 1e-12,
                "astra_1e154 grad[5]={}",
                g_got[5]
            );
        }
    }

    // Invalid sigma (`<= 0`, `NaN`, `+inf`) fail-closed check through Stage0ReducedTarget.
    let mut fg_bad = FactorGraph::new();
    fg_bad
        .add_block("b", VarType::Continuous, &[5], false)
        .unwrap();
    fg_bad
        .add_block("sigma", VarType::Continuous, &[], false)
        .unwrap();
    fg_bad
        .add_block("z", VarType::Continuous, &[], false)
        .unwrap();
    for i in 0..5 {
        fg_bad
            .add_factor(format!("bp_{i}"), FactorKind::StdNormal, &[Expr::slot(i)])
            .unwrap();
        fg_bad
            .add_factor(
                format!("bern_{i}"),
                FactorKind::BernoulliLogit { y: true },
                &[Expr::slot(i)],
            )
            .unwrap();
    }
    fg_bad
        .add_factor("zp", FactorKind::StdNormal, &[Expr::slot(6)])
        .unwrap();
    let sum_b = Expr::slot(0) + Expr::slot(1) + Expr::slot(2) + Expr::slot(3) + Expr::slot(4);
    fg_bad
        .add_factor(
            "wide",
            FactorKind::Normal,
            &[Expr::c(1.0), sum_b, Expr::slot(5)],
        )
        .unwrap();
    fg_bad
        .add_factor(
            "obs_b0",
            FactorKind::Normal,
            &[Expr::c(0.0), Expr::slot(0), Expr::slot(5)],
        )
        .unwrap();
    fg_bad
        .add_factor(
            "obs_z",
            FactorKind::Normal,
            &[Expr::c(0.0), Expr::slot(6), Expr::slot(5)],
        )
        .unwrap();
    let plan_bad = plan_compile(&fg_bad, &PlannerConfig::default()).expect("plan bad");
    let target_bad = Stage0ReducedTarget::new(plan_bad.reduced());
    for bad_sigma in [0.0_f64, -1.0, f64::NAN, f64::INFINITY] {
        let theta = [0.0, 0.0, 0.0, 0.0, 0.0, bad_sigma];
        assert_eq!(
            target_bad.log_density(&theta),
            f64::NEG_INFINITY,
            "Stage0ReducedTarget must reject sigma={bad_sigma}"
        );
        let mut g = [42.0; 6];
        assert_eq!(
            target_bad.log_density_grad(&theta, &mut g),
            f64::NEG_INFINITY,
            "Stage0ReducedTarget grad must reject sigma={bad_sigma}"
        );
        assert_eq!(g, [0.0; 6]);
    }
}
