use super::helpers::{expr_dag_within_budget, gather_tensor};
use super::*;
use numenomics_ir::graph::{LinearGaussianSpec, OffsetKind};
use numenomics_model::Literal;
use numenomics_model::{DimKind, Size, SourceSpan};

#[test]
fn large_design_declines_optional_symbolic_copy_before_allocation() {
    let model = numenomics_syntax::compile_source(
        "model demo[N,P](X: real[N,P]) { a ~ normal(0,1) }",
        &numenomics_syntax::ModuleRegistry::new(),
        None,
    )
    .unwrap();
    let d = model.to_constrained_density();
    let dims = &d.data_vars[0].ty.dims;
    let fits = |n, p| fits_symbolic_input_budget(&d, &BTreeMap::from([(dims[0], n), (dims[1], p)]));
    assert!(fits(8_000, 90));
    assert!(!fits(400_000, 90));
    assert!(!fits(usize::MAX, 2));
}

fn assert_fg_val_eq(a: &FgVal, b: &FgVal) {
    match (a, b) {
        (FgVal::Pure(ea), FgVal::Pure(eb)) => {
            assert_eq!(format!("{ea:?}"), format!("{eb:?}"));
        }
        (FgVal::Opaque(da), FgVal::Opaque(db)) => assert_eq!(da, db),
        _ => panic!("FgVal variant mismatch: {a:?} vs {b:?}"),
    }
}

fn assert_fg_tensor_eq(a: &FgTensor, b: &FgTensor) {
    assert_eq!(a.dims, b.dims);
    assert_eq!(a.shape, b.shape);
    assert_eq!(a.data.len(), b.data.len());
    for (va, vb) in a.data.iter().zip(&b.data) {
        assert_fg_val_eq(va, vb);
    }
}

fn assert_gather_matches_owned(
    ctx: &mut FgLowerCtx<'_>,
    gather_expr: ExprId,
    source: ExprId,
    dim: DimId,
    axis: usize,
    index: ExprId,
) {
    let fast = ctx.lower_expr(gather_expr);
    let owned = ctx.lower_expr(source).and_then(|src| {
        ctx.lower_expr(index)
            .and_then(|idx| gather_tensor(&src, dim, axis, &idx))
    });
    match (fast, owned) {
        (Ok(tf), Ok(to)) => assert_fg_tensor_eq(&tf, &to),
        (Err(ef), Err(eo)) => assert_eq!(ef, eo, "error message mismatch"),
        (f, o) => panic!("fast vs owned result mismatch: fast={f:?}, owned={o:?}"),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn borrowed_gather_matches_owned_across_1d_multidim_nested_and_error_cases() {
    let span = SourceSpan::SYNTHETIC;
    let mut model = Model::new("gather_test", None, span);
    let d0 = model.add_dim("D0", Size::Static(3), DimKind::Set, span);
    let d1 = model.add_dim("D1", Size::Static(4), DimKind::Set, span);
    let d2 = model.add_dim("D2", Size::Static(2), DimKind::Set, span);
    let d_obs = model.add_dim("Obs", Size::Static(3), DimKind::Set, span);

    let v_id = VarId(0);
    let mat_id = VarId(1);
    let sq_id = VarId(2);
    let t3_id = VarId(3);
    let idx_scalar_id = VarId(4);
    let idx_vec_id = VarId(5);
    let idx_2d_id = VarId(6);
    let idx_oob_id = VarId(7);
    let missing_id = VarId(99);

    let mut density = model.to_constrained_density();

    let e_ref = |d: &mut Density<numenomics_model::Constrained>, vid: VarId| {
        d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(vid),
                dims: Vec::new(),
            },
            span,
        )
    };
    let e_const = |d: &mut Density<numenomics_model::Constrained>, x: f64| {
        d.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(x)),
                dims: Vec::new(),
            },
            span,
        )
    };
    let e_plate = |d: &mut Density<numenomics_model::Constrained>, dim: DimId| {
        d.exprs.push(
            ExprKind::Atom {
                atom: Atom::PlateIndex(dim),
                dims: Vec::new(),
            },
            span,
        )
    };

    let ref_v = e_ref(&mut density, v_id);
    let ref_mat = e_ref(&mut density, mat_id);
    let ref_sq = e_ref(&mut density, sq_id);
    let ref_t3 = e_ref(&mut density, t3_id);
    let ref_idx_scalar = e_ref(&mut density, idx_scalar_id);
    let ref_idx_vec = e_ref(&mut density, idx_vec_id);
    let ref_idx_2d = e_ref(&mut density, idx_2d_id);
    let ref_idx_oob = e_ref(&mut density, idx_oob_id);
    let ref_missing = e_ref(&mut density, missing_id);

    let c_0 = e_const(&mut density, 0.0);
    let c_1 = e_const(&mut density, 1.0);
    let c_2 = e_const(&mut density, 2.0);
    let c_neg1 = e_const(&mut density, -1.0);
    let c_oob = e_const(&mut density, 4.0);
    let plate_obs = e_plate(&mut density, d_obs);

    // 1D: (Ref, Const), (Ref, PlateIndex), (Ref, Ref scalar), (Ref, Ref vector)
    let g_1d_const = density.exprs.push(
        ExprKind::Gather {
            source: ref_v,
            dim: d0,
            axis: 0,
            index: c_2,
        },
        span,
    );
    let g_1d_plate = density.exprs.push(
        ExprKind::Gather {
            source: ref_v,
            dim: d0,
            axis: 0,
            index: plate_obs,
        },
        span,
    );
    let g_1d_ref_scalar = density.exprs.push(
        ExprKind::Gather {
            source: ref_v,
            dim: d0,
            axis: 0,
            index: ref_idx_scalar,
        },
        span,
    );
    let g_1d_ref_vec = density.exprs.push(
        ExprKind::Gather {
            source: ref_v,
            dim: d0,
            axis: 0,
            index: ref_idx_vec,
        },
        span,
    );

    // 2D matrix [D0=3, D1=4]: gather axis 0 and axis 1
    let g_2d_ax0 = density.exprs.push(
        ExprKind::Gather {
            source: ref_mat,
            dim: d0,
            axis: 0,
            index: c_1,
        },
        span,
    );
    let g_2d_ax1 = density.exprs.push(
        ExprKind::Gather {
            source: ref_mat,
            dim: d1,
            axis: 0,
            index: ref_idx_vec,
        },
        span,
    );
    // 2D square matrix [D0=3, D0=3]: repeated dim, axis_occ = 0 and axis_occ = 1
    let g_sq_occ0 = density.exprs.push(
        ExprKind::Gather {
            source: ref_sq,
            dim: d0,
            axis: 0,
            index: c_1,
        },
        span,
    );
    let g_sq_occ1 = density.exprs.push(
        ExprKind::Gather {
            source: ref_sq,
            dim: d0,
            axis: 1,
            index: c_2,
        },
        span,
    );

    // 3D tensor [D2=2, D0=3, D1=4]: gather middle axis with 2D index tensor
    let g_3d_mid = density.exprs.push(
        ExprKind::Gather {
            source: ref_t3,
            dim: d0,
            axis: 0,
            index: ref_idx_2d,
        },
        span,
    );

    // Nested gather 1: Gather(Ref(v), index = Gather(Ref(idx_vec), index = PlateIndex(Obs)))
    let inner_idx_gather = density.exprs.push(
        ExprKind::Gather {
            source: ref_idx_vec,
            dim: d_obs,
            axis: 0,
            index: plate_obs,
        },
        span,
    );
    let g_nested_idx = density.exprs.push(
        ExprKind::Gather {
            source: ref_v,
            dim: d0,
            axis: 0,
            index: inner_idx_gather,
        },
        span,
    );

    // Nested gather 2: Gather(Gather(Ref(mat), D0, 0, c_1), D1, 0, c_2)
    let g_nested_src = density.exprs.push(
        ExprKind::Gather {
            source: g_2d_ax0,
            dim: d1,
            axis: 0,
            index: c_2,
        },
        span,
    );

    // Non-ref source + Ref index: Gather(Map(Add, Ref(v), 1.0), D0, 0, Ref(idx_vec))
    let v_plus_1 = density.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![ref_v, c_1],
        },
        span,
    );
    let g_expr_src_ref_idx = density.exprs.push(
        ExprKind::Gather {
            source: v_plus_1,
            dim: d0,
            axis: 0,
            index: ref_idx_vec,
        },
        span,
    );

    // Error cases: negative OOB, >= axis_len OOB, ref OOB, unresolved source, unresolved index
    let g_oob_neg = density.exprs.push(
        ExprKind::Gather {
            source: ref_v,
            dim: d0,
            axis: 0,
            index: c_neg1,
        },
        span,
    );
    let g_oob_hi = density.exprs.push(
        ExprKind::Gather {
            source: ref_v,
            dim: d0,
            axis: 0,
            index: c_oob,
        },
        span,
    );
    let g_oob_ref = density.exprs.push(
        ExprKind::Gather {
            source: ref_v,
            dim: d0,
            axis: 0,
            index: ref_idx_oob,
        },
        span,
    );
    let g_missing_src = density.exprs.push(
        ExprKind::Gather {
            source: ref_missing,
            dim: d0,
            axis: 0,
            index: c_oob, // also OOB: unresolved source must take precedence
        },
        span,
    );
    let g_missing_idx = density.exprs.push(
        ExprKind::Gather {
            source: ref_v,
            dim: d0,
            axis: 0,
            index: ref_missing,
        },
        span,
    );
    let g_missing_dim = density.exprs.push(
        ExprKind::Gather {
            source: ref_v,
            dim: d2,
            axis: 0,
            index: c_0,
        },
        span,
    );

    let dim_sizes = BTreeMap::from([(d0, 3), (d1, 4), (d2, 2), (d_obs, 3)]);
    let mut vars = BTreeMap::new();
    vars.insert(
        v_id,
        FgTensor::from_vec(
            vec![d0],
            vec![3],
            (0..3).map(|i| FgVal::Pure(Expr::slot(i))).collect(),
        ),
    );
    vars.insert(
        mat_id,
        FgTensor::from_vec(
            vec![d0, d1],
            vec![3, 4],
            (0..12).map(|i| FgVal::Pure(Expr::slot(i))).collect(),
        ),
    );
    vars.insert(
        sq_id,
        FgTensor::from_vec(
            vec![d0, d0],
            vec![3, 3],
            (0..9).map(|i| FgVal::Pure(Expr::slot(100 + i))).collect(),
        ),
    );
    vars.insert(
        t3_id,
        FgTensor::from_vec(
            vec![d2, d0, d1],
            vec![2, 3, 4],
            (0..24).map(|i| FgVal::Pure(Expr::slot(200 + i))).collect(),
        ),
    );
    vars.insert(idx_scalar_id, FgTensor::scalar(FgVal::Pure(Expr::c(1.0))));
    vars.insert(
        idx_vec_id,
        FgTensor::from_vec(
            vec![d_obs],
            vec![3],
            vec![
                FgVal::Pure(Expr::c(2.0)),
                FgVal::Pure(Expr::c(0.0)),
                FgVal::Pure(Expr::c(1.0)),
            ],
        ),
    );
    vars.insert(
        idx_2d_id,
        FgTensor::from_vec(
            vec![d2, d_obs],
            vec![2, 3],
            [0.0, 2.0, 1.0, 2.0, 1.0, 0.0]
                .into_iter()
                .map(|x| FgVal::Pure(Expr::c(x)))
                .collect(),
        ),
    );
    vars.insert(idx_oob_id, FgTensor::scalar(FgVal::Pure(Expr::c(3.0))));

    let mut fg = FactorGraph::new();
    let mut ctx = FgLowerCtx {
        plan: None,
        data: None,
        expected_dim: 0,
        density: &density,
        model: &model,
        dim_sizes: &dim_sizes,
        vars,
        plate_indices: BTreeMap::from([(d_obs, 2)]),
        unit_u_tensors: BTreeMap::new(),
        zero_sum_unconstrained_slots: BTreeMap::new(),
        thin_qr_cache: BTreeMap::new(),
        non_normal_slots: BTreeSet::new(),
        has_log_sum_exp: false,
        fg: &mut fg,
        factor_counter: 0,
    };

    let cases = [
        (g_1d_const, ref_v, d0, 0, c_2),
        (g_1d_plate, ref_v, d0, 0, plate_obs),
        (g_1d_ref_scalar, ref_v, d0, 0, ref_idx_scalar),
        (g_1d_ref_vec, ref_v, d0, 0, ref_idx_vec),
        (g_2d_ax0, ref_mat, d0, 0, c_1),
        (g_2d_ax1, ref_mat, d1, 0, ref_idx_vec),
        (g_sq_occ0, ref_sq, d0, 0, c_1),
        (g_sq_occ1, ref_sq, d0, 1, c_2),
        (g_3d_mid, ref_t3, d0, 0, ref_idx_2d),
        (g_nested_idx, ref_v, d0, 0, inner_idx_gather),
        (g_nested_src, g_2d_ax0, d1, 0, c_2),
        (g_expr_src_ref_idx, v_plus_1, d0, 0, ref_idx_vec),
        (g_oob_neg, ref_v, d0, 0, c_neg1),
        (g_oob_hi, ref_v, d0, 0, c_oob),
        (g_oob_ref, ref_v, d0, 0, ref_idx_oob),
        (g_missing_src, ref_missing, d0, 0, c_oob),
        (g_missing_idx, ref_v, d0, 0, ref_missing),
        (g_missing_dim, ref_v, d2, 0, c_0),
    ];
    for (gather_e, src_e, dim, axis, idx_e) in cases {
        assert_gather_matches_owned(&mut ctx, gather_e, src_e, dim, axis, idx_e);
    }

    // Spot-check that error cases really errored with expected diagnostics.
    assert!(
        ctx.lower_expr(g_oob_neg)
            .unwrap_err()
            .contains("out of bounds")
    );
    assert!(
        ctx.lower_expr(g_oob_hi)
            .unwrap_err()
            .contains("out of bounds")
    );
    assert!(
        ctx.lower_expr(g_oob_ref)
            .unwrap_err()
            .contains("out of bounds")
    );
    assert!(
        ctx.lower_expr(g_missing_src)
            .unwrap_err()
            .contains("unresolved var")
    );
    assert!(
        ctx.lower_expr(g_missing_idx)
            .unwrap_err()
            .contains("unresolved var")
    );
    assert!(
        ctx.lower_expr(g_missing_dim)
            .unwrap_err()
            .contains("not found")
    );
}

fn bind_num(src: &str, data: &BoundData) -> (crate::ReducedPosterior, ModelGraph) {
    let reg = numenomics_syntax::ModuleRegistry::new();
    let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile .num");
    let plan = crate::compile_plan(&model, crate::CompileOptions::default()).expect("compile_plan");
    let post = crate::ReducedPosterior::bind(plan, data).expect("bind posterior");
    let mg = post
        .build_model_graph(data, "num")
        .expect("build_model_graph");
    (post, mg)
}

fn assert_mg_parity(post: &crate::ReducedPosterior, mg: &ModelGraph, probes: &[Vec<f64>]) {
    use numenomics_ir::DensityScratch;
    use numenomics_model::{Outcome, Posterior};

    let cd = mg.compile_density().expect("compile_density");
    let mut sc = DensityScratch::default();
    let mut eval = post.evaluator();
    for q in probes {
        let mut g_post = vec![0.0; q.len()];
        let Outcome::Finite(lp_post) = eval.value_grad(q, &mut g_post) else {
            panic!("posterior eval failed at {q:?}");
        };
        let mut g_cd = vec![0.0; q.len()];
        let lp_cd = cd.log_density_grad(q, &mut g_cd, &mut sc);
        assert!(
            (lp_cd - lp_post).abs() < 1e-12 * (1.0 + lp_post.abs()),
            "CompiledDensity logp mismatch at {q:?}: cd={lp_cd} post={lp_post}"
        );
        for (i, (&a, &b)) in g_cd.iter().zip(&g_post).enumerate() {
            assert!(
                (a - b).abs() < 1e-11 * (1.0 + b.abs()),
                "CompiledDensity grad[{i}] mismatch at {q:?}: cd={a} post={b}"
            );
        }
        let mut g_fg = vec![0.0; q.len()];
        let lp_fg = mg
            .graph
            .eval_log_density_grad(q, &mut g_fg)
            .expect("FactorGraph eval_log_density_grad");
        assert!(
            (lp_fg - lp_post).abs() < 1e-12 * (1.0 + lp_post.abs()),
            "FactorGraph logp mismatch at {q:?}: fg={lp_fg} post={lp_post}"
        );
        for (i, (&a, &b)) in g_fg.iter().zip(&g_post).enumerate() {
            assert!(
                (a - b).abs() < 1e-11 * (1.0 + b.abs()),
                "FactorGraph grad[{i}] mismatch at {q:?}: fg={a} post={b}"
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn half_and_positive_scalar_priors_lower_to_l2_with_exact_parity() {
    let src = r"
model all_priors {
s_t: positive ~ half_student_t(3.0, 10.0)
s_c: positive ~ half_cauchy(5.0)
g: positive ~ gamma(2.5, 1.7)
ig: positive ~ inv_gamma(3.0, 2.0)
p: unit ~ beta(2.0, 4.0)
ln: positive ~ log_normal(0.5, 0.75)
}
";
    let (post, mg) = bind_num(src, &BoundData::new());
    assert_eq!(mg.lift_level, numenomics_ir::LiftLevel::L2);
    assert!(!mg.graph.has_opaque());
    assert_eq!(
        mg.density_audit_provenance(false),
        numenomics_ir::DensityAuditProvenance::DirectFromGraph
    );
    assert_mg_parity(
        &post,
        &mg,
        &[
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![-0.7, 0.4, -0.2, 0.9, -1.1, 0.3],
            vec![1.3, -1.2, 0.8, -0.6, 0.7, -0.9],
        ],
    );

    // Negative controls on support: unconstrained `x: real` with ALL SIX newly lowered
    // scalar priors must evaluate to `-inf` (never `NaN` or finite) outside their support
    // in both `FactorGraph::eval_log_density` and `FactorGraph::eval_log_density_grad`,
    // matching `ReducedPosterior`.
    let oos_cases: &[(&str, &[f64], &[f64])] = &[
        (
            "model unc_half_t { x: real ~ half_student_t(3.0, 10.0) }",
            &[-2.0, 0.0],
            &[0.5, 2.5],
        ),
        (
            "model unc_half_c { x: real ~ half_cauchy(5.0) }",
            &[-1.5, 0.0],
            &[0.4, 3.0],
        ),
        (
            "model unc_gamma1 { x: real ~ gamma(1.0, 2.0) }",
            &[-0.7, 0.0],
            &[0.5, 2.0],
        ),
        (
            "model unc_gamma2 { x: real ~ gamma(2.5, 1.7) }",
            &[-0.7, 0.0],
            &[0.5, 2.0],
        ),
        (
            "model unc_inv_gamma { x: real ~ inv_gamma(2.0, 1.0) }",
            &[-0.7, 0.0],
            &[0.5, 2.0],
        ),
        (
            "model unc_beta1 { x: real ~ beta(1.0, 1.0) }",
            &[-0.3, 0.0, 1.0, 1.5],
            &[0.25, 0.75],
        ),
        (
            "model unc_beta2 { x: real ~ beta(2.0, 4.0) }",
            &[-0.3, 0.0, 1.0, 1.5],
            &[0.25, 0.75],
        ),
        (
            "model unc_log_norm { x: real ~ log_normal(0.0, 1.0) }",
            &[-0.7, 0.0],
            &[0.5, 2.0],
        ),
    ];
    for &(case_src, bad_xs, good_xs) in oos_cases {
        let (u_post, u_mg) = bind_num(case_src, &BoundData::new());
        assert_eq!(u_mg.lift_level, numenomics_ir::LiftLevel::L2);
        let mut u_eval = numenomics_model::Posterior::evaluator(&u_post);
        for &bad_x in bad_xs {
            let lp_fg = u_mg
                .graph
                .eval_log_density(&[bad_x])
                .expect("eval_log_density");
            assert!(
                !lp_fg.is_finite(),
                "{case_src}: eval_log_density at {bad_x} must be non-finite (outside support), got {lp_fg}"
            );
            let mut g_fg = [1.0];
            let lp_fg_g = u_mg
                .graph
                .eval_log_density_grad(&[bad_x], &mut g_fg)
                .expect("eval_log_density_grad");
            assert!(
                !lp_fg_g.is_finite(),
                "{case_src}: eval_log_density_grad at {bad_x} must be non-finite (outside support), got {lp_fg_g}"
            );
            assert_eq!(g_fg[0], 0.0, "{case_src}: out-of-support grad must be 0.0");
            if let Ok(u_cd) = u_mg.compile_density() {
                let mut sc = numenomics_ir::DensityScratch::default();
                let mut g_cd = [1.0];
                let lp_cd = u_cd.log_density_grad(&[bad_x], &mut g_cd, &mut sc);
                assert_eq!(
                    lp_cd,
                    f64::NEG_INFINITY,
                    "{case_src}: CompiledDensity at {bad_x} must return -inf, got {lp_cd}"
                );
            }
            let mut g_post = [0.0];
            assert!(
                matches!(
                    u_eval.value_grad(&[bad_x], &mut g_post),
                    numenomics_model::Outcome::OutsideSupport
                ),
                "{case_src}: ReducedPosterior must be OutsideSupport at {bad_x}"
            );
        }
        for &good_x in good_xs {
            let mut g_fg = [0.0];
            let lp_fg = u_mg
                .graph
                .eval_log_density_grad(&[good_x], &mut g_fg)
                .expect("in-support fg eval");
            let mut g_post = [0.0];
            let numenomics_model::Outcome::Finite(lp_post) =
                u_eval.value_grad(&[good_x], &mut g_post)
            else {
                panic!("{case_src}: expected Finite at {good_x}");
            };
            assert!(
                (lp_fg - lp_post).abs() < 1e-12 * (1.0 + lp_post.abs()),
                "{case_src} lp mismatch at {good_x}: fg={lp_fg} post={lp_post}"
            );
            assert!(
                (g_fg[0] - g_post[0]).abs() < 1e-11 * (1.0 + g_post[0].abs()),
                "{case_src} grad mismatch at {good_x}: fg={} post={}",
                g_fg[0],
                g_post[0]
            );
        }
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn linear_regression_patterns_emit_hoistable_linear_gaussian_and_fallback_cleanly() {
    let n = 40_usize;
    let k = 6_usize;
    let xc: Vec<f64> = (0..n * k)
        .map(|idx| (((idx * 7 + 3) as f64) * 0.19).sin())
        .collect();
    let y: Vec<f64> = (0..n).map(|i| 7.5 + ((i as f64) * 0.13).cos()).collect();
    let data = BoundData::new()
        .with_dim("N", n)
        .with_dim("Kc", k)
        .with_reals("Xc", xc)
        .with_reals("Y", y);

    // 1. Diamonds pattern: `Intercept ~ student_t`, `sigma ~ half_student_t`, `mu = Intercept + Xc @ b`.
    let diamonds_src = r"
model diamonds_unit[N, Kc](Xc: real[N, Kc], Y: real[N]) {
b: real[Kc] ~ normal(0.0, 1.0)
Intercept ~ student_t(3.0, 8.0, 10.0)
sigma: positive ~ half_student_t(3.0, 10.0)
mu = Intercept + Xc @ b
plate i in N {
    observe Y[i] ~ normal(mu[i], sigma)
}
}
";
    let (post, mg) = bind_num(diamonds_src, &data);
    assert_eq!(mg.lift_level, numenomics_ir::LiftLevel::L2);
    assert_eq!(mg.hoisted_linear_predictors, 1);
    let lg_specs: Vec<&LinearGaussianSpec> = mg
        .graph
        .factors()
        .iter()
        .filter_map(|f| match &f.kind {
            IrFactorKind::LinearGaussian(s) => Some(s.as_ref()),
            _ => None,
        })
        .collect();
    assert_eq!(lg_specs.len(), 1);
    assert_eq!(lg_specs[0].n, n);
    assert_eq!(
        lg_specs[0].p, k,
        "student_t Intercept promoted to Scalar offset"
    );
    assert_eq!(lg_specs[0].offset, OffsetKind::Scalar);
    assert_eq!(mg.schur_blocks.len(), 1);
    assert_eq!(mg.schur_blocks[0].elim_coords.len(), k);
    assert!(mg.schur_blocks[0].sparse_prec_exprs.is_some());
    assert_mg_parity(
        &post,
        &mg,
        &[vec![0.1, -0.2, 0.3, -0.4, 0.2, -0.1, 7.6, -1.5]],
    );

    // 2. Gaussian intercept + inline `dot(Xc[i], b)`: intercept stays in design (`p = k + 1`).
    let gauss_int_src = r"
model gauss_int[N, Kc](Xc: real[N, Kc], Y: real[N]) {
alpha ~ normal(0.0, 5.0)
b: real[Kc] ~ normal(0.0, 1.0)
sigma: positive ~ half_normal(2.0)
plate i in N {
    observe Y[i] ~ normal(alpha + dot(Xc[i], b), sigma)
}
}
";
    let (post2, mg2) = bind_num(gauss_int_src, &data);
    assert_eq!(mg2.hoisted_linear_predictors, 1);
    let lg2 = mg2
        .graph
        .factors()
        .iter()
        .find_map(|f| match &f.kind {
            IrFactorKind::LinearGaussian(s) => Some(s.as_ref()),
            _ => None,
        })
        .expect("LinearGaussian factor");
    assert_eq!(lg2.p, k + 1);
    assert_eq!(lg2.offset, OffsetKind::None);
    assert_mg_parity(
        &post2,
        &mg2,
        &[vec![7.2, 0.1, -0.2, 0.3, -0.1, 0.2, -0.3, -0.8]],
    );

    // 3. Nonlinear scalar offset `mu = exp(log_alpha) + Xc @ b` with `half_cauchy` noise.
    let vec_offset_src = r"
model vec_offset[N, Kc](Xc: real[N, Kc], Y: real[N]) {
b: real[Kc] ~ normal(0.0, 1.0)
log_alpha ~ normal(0.0, 2.0)
sigma: positive ~ half_cauchy(5.0)
mu = exp(log_alpha) + Xc @ b
plate i in N {
    observe Y[i] ~ normal(mu[i], sigma)
}
}
";
    let (post3, mg3) = bind_num(vec_offset_src, &data);
    assert_eq!(mg3.hoisted_linear_predictors, 1);
    let lg3 = mg3
        .graph
        .factors()
        .iter()
        .find_map(|f| match &f.kind {
            IrFactorKind::LinearGaussian(s) => Some(s.as_ref()),
            _ => None,
        })
        .expect("LinearGaussian factor");
    assert_eq!(lg3.p, k);
    assert_eq!(lg3.offset, OffsetKind::Scalar);
    assert_mg_parity(
        &post3,
        &mg3,
        &[vec![0.2, -0.1, 0.3, -0.2, 0.1, -0.3, 1.2, -0.5]],
    );

    // 4. Fallback control: nonlinear mean `sin(dot(Xc[i], b))` must not emit LinearGaussian
    //    and must still match `ReducedPosterior` exactly.
    let nonlin_src = r"
model nonlin_reg[N, Kc](Xc: real[N, Kc], Y: real[N]) {
b: real[Kc] ~ normal(0.0, 1.0)
sigma: positive ~ half_normal(2.0)
plate i in N {
    observe Y[i] ~ normal(sin(dot(Xc[i], b)), sigma)
}
}
";
    let (post4, mg4) = bind_num(nonlin_src, &data);
    assert_eq!(mg4.hoisted_linear_predictors, 0);
    assert_mg_parity(&post4, &mg4, &[vec![0.2, -0.1, 0.3, -0.2, 0.1, -0.3, -0.4]]);

    // 5. Sparsity guard: sparse crossed-effects design (`200 x 100`, 2 nonzeros/row -> 2% dense)
    //    must stay sparse (0 `LinearGaussian` factors) so diagonal Schur blocks are preserved.
    let crossed_src = r"
model sparse_crossed[N, G1, G2](g1: index[G1][N], g2: index[G2][N], y: real[N]) {
a: real[G1] ~ normal(0.0, 1.0)
b: real[G2] ~ normal(0.0, 1.0)
sigma: positive ~ half_normal(2.0)
plate i in N {
    observe y[i] ~ normal(a[g1[i]] + b[g2[i]], sigma)
}
}
";
    let (nc, g1_len, g2_len) = (200_usize, 50_usize, 50_usize);
    let g1_idx: Vec<usize> = (0..nc).map(|i| i % g1_len).collect();
    let g2_idx: Vec<usize> = (0..nc).map(|i| (i * 7 + 3) % g2_len).collect();
    let yc: Vec<f64> = (0..nc).map(|i| ((i as f64) * 0.23).sin()).collect();
    let crossed_data = BoundData::new()
        .with_dim("N", nc)
        .with_dim("G1", g1_len)
        .with_dim("G2", g2_len)
        .with_indices("g1", &g1_idx)
        .with_indices("g2", &g2_idx)
        .with_reals("y", yc);
    let (post5, mg5) = bind_num(crossed_src, &crossed_data);
    assert_eq!(
        mg5.hoisted_linear_predictors, 0,
        "sparse 200x100 crossed-effects design must not densify into LinearGaussian"
    );
    assert!(
        mg5.graph
            .factors()
            .iter()
            .all(|f| !matches!(f.kind, IrFactorKind::LinearGaussian(_))),
        "sparse crossed-effects design must keep scalar Normal factors"
    );
    assert!(
        mg5.schur_blocks.iter().any(|b| b.is_diagonal),
        "sparse crossed-effects design must preserve diagonal Schur blocks"
    );
    let q5: Vec<f64> = (0..mg5.dim)
        .map(|i| 0.05 * ((i as f64) * 0.19).cos())
        .collect();
    assert_mg_parity(&post5, &mg5, &[q5]);
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn partial_centering_lowers_to_l2_model_graph_with_exact_parity() {
    use numenomics_model::Posterior;

    // Non-Gaussian hierarchical GLMM: Pass 4 Gaussian collapse does not apply, so Pass 5
    // continuous partial centering fires with per-group alphas across heterogeneous counts.
    let src = r"
model hier_glmm_pc[G, N](g: index[G][N], y: int[N]) {
mu ~ normal(0.0, 2.0)
tau: positive ~ half_normal(1.5)
plate j in G {
    alpha[j] ~ normal(mu, tau)
}
plate i in N {
    observe y[i] ~ bernoulli_logit(alpha[g[i]])
}
}
";
    let mut g_idx = Vec::new();
    let mut y_vals = Vec::new();
    let counts = [1_usize, 2, 5, 12, 20];
    for (grp, &cnt) in counts.iter().enumerate() {
        for k in 0..cnt {
            g_idx.push(grp);
            y_vals.push(i64::from((grp + k) % 2 == 0));
        }
    }
    let data = BoundData::new()
        .with_dim("G", counts.len())
        .with_dim("N", g_idx.len())
        .with_indices("g", &g_idx)
        .with_ints("y", y_vals);
    let reg = numenomics_syntax::ModuleRegistry::new();
    let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile .num");
    let plan = crate::compile_plan_for_data(&model, crate::CompileOptions::default(), Some(&data))
        .expect("compile_plan_for_data");
    assert!(
        !plan.partial_centerings.is_empty(),
        "expected partial_center to fire on heterogeneous hierarchical GLMM"
    );
    let post = crate::ReducedPosterior::bind(plan, &data).expect("bind posterior");
    let mg = post
        .build_model_graph(&data, "num")
        .expect("partial_center plan must build ModelGraph");
    assert_eq!(mg.dim, post.layout().total_dim);
    let q1: Vec<f64> = (0..mg.dim)
        .map(|i| 0.15 * ((i as f64) + 1.0).sin())
        .collect();
    let q2: Vec<f64> = (0..mg.dim)
        .map(|i| -0.25 + 0.1 * ((i as f64) * 0.7).cos())
        .collect();
    assert_mg_parity(&post, &mg, &[q1, q2]);
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn thin_qr_regression_lowers_to_l2_model_graph_with_exact_parity() {
    use numenomics_model::Posterior;

    let src = r"
model collinear_lm[N, P](X: real[N, P], y: real[N]) {
alpha ~ normal(0.0, 5.0)
beta: real[P] ~ normal(0.0, 3.0)
sigma: positive ~ half_normal(2.0)
mu = alpha + X @ beta
plate i in N {
    observe y[i] ~ normal(mu[i], sigma)
}
}
";
    let n_obs = 16_usize;
    let n_pred = 3_usize;
    let mut x_vals = Vec::with_capacity(n_obs * n_pred);
    let mut y_vals = Vec::with_capacity(n_obs);
    for row in 0..n_obs {
        let t_row = (row as f64 - 7.5) / 5.0;
        let x0 = t_row;
        let x1 = 0.95 * t_row + 0.08 * ((row as f64) * 0.9).sin();
        let x2 = -0.85 * t_row + 0.12 * ((row as f64) * 1.3).cos();
        x_vals.extend_from_slice(&[x0, x1, x2]);
        y_vals.push(0.5 + 1.2 * x0 - 0.4 * x1 + 0.2 * x2 + 0.1 * ((row as f64) * 0.5).sin());
    }
    let data = BoundData::new()
        .with_dim("N", n_obs)
        .with_dim("P", n_pred)
        .with_reals("X", x_vals)
        .with_reals("y", y_vals);
    let reg = numenomics_syntax::ModuleRegistry::new();
    let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile .num");
    let plan = crate::compile_plan_for_data(&model, crate::CompileOptions::default(), Some(&data))
        .expect("compile_plan_for_data");
    assert!(
        !plan.thin_qr_rewrites.is_empty(),
        "expected thin_qr to fire on collinear design matrix"
    );
    let post = crate::ReducedPosterior::bind(plan, &data).expect("bind posterior");
    let mg = post
        .build_model_graph(&data, "num")
        .expect("thin_qr plan must build ModelGraph");
    assert_eq!(mg.dim, post.layout().total_dim);
    let q1: Vec<f64> = (0..mg.dim)
        .map(|i| 0.2 * ((i as f64) * 0.8 + 0.3).sin())
        .collect();
    let q2: Vec<f64> = (0..mg.dim)
        .map(|i| -0.15 + 0.12 * ((i as f64) * 1.1).cos())
        .collect();
    assert_mg_parity(&post, &mg, &[q1, q2]);
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn thin_qr_with_leading_affine_peel_lowers_and_matches_peeled_density_parity() {
    use numenomics_model::Posterior;

    let src = r"
model salted_peel_qr[seq D = 5](A: real[D, D], b: real[D], log_abs_det_A: real) {
z: real[D] ~ flat()
u = A @ z + b
mu = u[0]
log_tau = u[1]
tau = exp(log_tau)
potential(z) += normal_lpdf(mu, 0.0, 2.0)
    + normal_lpdf(tau, 0.0, 1.0) + log(2.0) + log_tau
    + normal_lpdf(u[2], mu, tau)
    + normal_lpdf(u[3], mu, tau)
    + normal_lpdf(u[4], mu, tau)
    + log_abs_det_A
}
";
    let dim = 5_usize;
    let mut flat_a = vec![0.0_f64; dim * dim];
    for row in 0..dim {
        flat_a[row * dim + row] = 1.2 + 0.05 * (row % 5) as f64;
        if row + 1 < dim {
            flat_a[(row + 1) * dim + row] = 0.15 * if row % 2 == 0 { 1.0 } else { -1.0 };
            flat_a[row * dim + (row + 1)] = 0.07;
        }
    }
    let shift: Vec<f64> = (0..dim).map(|i| -0.25 + 0.1 * (i % 4) as f64).collect();
    let orig_peel = AffinePeel::new(flat_a.clone(), shift.clone(), dim, "u").expect("invertible A");
    let data = BoundData::new()
        .with_reals("A", flat_a)
        .with_reals("b", shift)
        .with_reals("log_abs_det_A", vec![orig_peel.log_abs_det_a]);
    let reg = numenomics_syntax::ModuleRegistry::new();
    let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile .num");
    let plan = crate::compile_plan_for_data(&model, crate::CompileOptions::default(), Some(&data))
        .expect("compile_plan_for_data");
    assert!(
        !plan.thin_qr_rewrites.is_empty(),
        "expected thin_qr on 5x5 salted matrix"
    );
    let post = crate::ReducedPosterior::bind(plan, &data).expect("bind posterior");
    let mg = post
        .build_model_graph(&data, "num")
        .expect("thin_qr + affine peel must still build ModelGraph");
    let peel = mg
        .affine_peel
        .as_ref()
        .expect("expected Pass 0 affine peel after Thin-QR");
    assert_eq!(
        mg.funnel_edges.len(),
        3,
        "expected 3 funnel edges in u-space"
    );

    let peeled_cd = mg
        .compile_peeled_density()
        .expect("peeled density present")
        .expect("compile_peeled_density");
    let mut sc = numenomics_ir::DensityScratch::default();
    let mut eval = post.evaluator();
    let theta = vec![0.1, -0.2, 0.3, -0.15, 0.25];
    let mut g_post = vec![0.0; dim];
    let numenomics_model::Outcome::Finite(lp_post) = eval.value_grad(&theta, &mut g_post) else {
        panic!("posterior eval failed");
    };
    let mut u_vec = vec![0.0; dim];
    for row in 0..dim {
        let mut acc = peel.shift_b[row];
        for col in 0..dim {
            acc += peel.matrix_a[row * dim + col] * theta[col];
        }
        u_vec[row] = acc;
    }
    let mut g_u = vec![0.0; dim];
    let lp_u = peeled_cd.log_density_grad(&u_vec, &mut g_u, &mut sc);
    assert!(
        (lp_u - lp_post).abs() < 1e-11 * (1.0 + lp_post.abs()),
        "peeled logp mismatch: lp_u={lp_u}, lp_post={lp_post}"
    );
    let mut g_theta_from_peel = vec![0.0; dim];
    for col in 0..dim {
        let mut acc = 0.0;
        for row in 0..dim {
            acc += peel.matrix_a[row * dim + col] * g_u[row];
        }
        g_theta_from_peel[col] = acc;
    }
    for col in 0..dim {
        assert!(
            (g_theta_from_peel[col] - g_post[col]).abs() < 1e-11 * (1.0 + g_post[col].abs()),
            "peeled grad[{col}] mismatch: peel={} post={}",
            g_theta_from_peel[col],
            g_post[col]
        );
    }
}

#[test]
fn build_native_model_graph_bails_out_on_multi_obs_eliminations() {
    let src = r"
model multi_obs_peel[G](y1: real[G], y2: real[G]) {
mu ~ normal(0, 5)
tau: positive ~ half_normal(2)
sigma: positive ~ half_normal(2)
plate g in G {
    alpha[g] ~ normal(mu, tau)
    observe y1[g] ~ normal(alpha[g], sigma)
    observe y2[g] ~ normal(alpha[g], sigma)
}
}
";
    let reg = numenomics_syntax::ModuleRegistry::new();
    let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
    let plan = crate::compile_plan(&model, crate::CompileOptions::default()).expect("compile_plan");
    assert!(
        !plan.multi_obs_eliminations.is_empty(),
        "expected multi_obs_eliminations to fire on multi_obs_peel"
    );
    let bound = BoundData::new()
        .with_dim("G", 3)
        .with_reals("y1", vec![0.5, -0.3, 1.2])
        .with_reals("y2", vec![0.7, -0.1, 0.9]);
    let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
    assert!(
        post.build_model_graph(&bound, "num").is_none(),
        "build_native_model_graph MUST return None when multi_obs_eliminations is non-empty"
    );
}

#[test]
fn parameter_independent_opaque_factor_emits_opaque_leaf_and_fails_compile_density_closed() {
    // A constant (parameter-independent) truncated observation has empty parameter `deps`.
    // `emit_opaque_deps` must still emit an `OpaqueLeaf` so `mg.compile_density()` fails
    // closed instead of silently dropping constant log-density mass under `ExactNorm`.
    let src = r"
model const_opaque_mass(y_const: real, y_obs: real) {
mu ~ normal(0, 2)
observe y_obs ~ normal(mu, 1)
observe y_const ~ normal(0.0, 1.0) | trunc(-2.0, 2.0)
}
";
    let reg = numenomics_syntax::ModuleRegistry::new();
    let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
    let plan = crate::compile_plan(&model, crate::CompileOptions::default()).expect("compile_plan");
    let bound = BoundData::new()
        .with_reals("y_const", vec![0.25])
        .with_reals("y_obs", vec![0.5]);
    let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
    let mg = post
        .build_model_graph(&bound, "num")
        .expect("build_model_graph");
    assert!(
        mg.graph.has_opaque(),
        "parameter-independent opaque factor MUST mark FactorGraph::has_opaque() = true"
    );
    assert!(
        mg.compile_density().is_err(),
        "ModelGraph::compile_density() MUST fail closed on parameter-independent opaque factor"
    );
}

#[test]
fn constant_mv_normal_and_mv_normal_chol_fail_compile_density_closed() {
    // Constant `mv_normal` and `mv_normal_chol` observations contribute a non-zero constant
    // log-density (`-0.5 * (2*ln(2*pi) + 1^2 + 2^2) ≈ -4.337877` nats) with empty parameter
    // dependencies. Both MUST emit an `OpaqueLeaf` so `mg.compile_density()` fails closed
    // instead of silently dropping constant mass under `ExactNorm`.
    let reg = numenomics_syntax::ModuleRegistry::new();
    for (name, dist_call) in [
        ("const_mvn", "observe y ~ mv_normal(m0, S0)"),
        ("const_mvn_chol", "observe y ~ mv_normal_chol(m0, S0)"),
    ] {
        let src = format!(
            r"
model {name}[D = 2](y: real[D], m0: real[D], S0: real[D, D]) {{
mu ~ normal(0, 2)
{dist_call}
}}
"
        );
        let model = numenomics_syntax::compile_source(&src, &reg, Some(name)).expect("compile");
        let plan =
            crate::compile_plan(&model, crate::CompileOptions::default()).expect("compile_plan");
        let bound = BoundData::new()
            .with_reals("y", vec![1.0, 2.0])
            .with_reals("m0", vec![0.0, 0.0])
            .with_reals("S0", vec![1.0, 0.0, 0.0, 1.0]);
        let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
        let mg = post
            .build_model_graph(&bound, "num")
            .expect("build_model_graph");
        assert!(
            mg.graph.has_opaque(),
            "{name}: constant multivariate normal factor MUST mark FactorGraph::has_opaque() = true"
        );
        assert!(
            mg.compile_density().is_err(),
            "{name}: ModelGraph::compile_density() MUST fail closed instead of dropping constant log-density mass"
        );
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names
)]
fn probit_potential_with_normal_cdf_and_select_compiles_to_l2_with_exact_parity() {
    // Mirrors `v09_german_credit_probit.num`: `potential` using `normal_cdf` + `select`
    // with asymptotic tail `else` arm (`1/(z*z)` and `log(-z)`), weighted by `y[n]` and
    // `1 - y[n]`. Verifies L2 compilation (`!has_opaque()`), `CondBranchBatch` fusion,
    // exact value & reverse-AD parity vs `ReducedPosterior`, `RefInterpreter`, and FD on
    // both all-`then` and mixed `then`/`else` points, plus extreme overflow rejection.
    let src = r"
model probit_select_test[N, P](X: real[N, P], y: real[N]) {
weights: real[P] ~ normal(0.0, 2.0)
eta = X @ weights
plate n in N {
    z = eta[n]
    nz = -z
    iz2 = 1.0 / (z * z)
    iz2_neg = 1.0 / (nz * nz)
    lp_pos = select(
        z >= -20.0,
        log(normal_cdf(z)),
        -0.5 * z * z - log(-z) - 0.9189385332046727
            + log1p(-1.0 * iz2 + 2.5 * iz2 * iz2)
    )
    lp_neg = select(
        nz >= -20.0,
        log(normal_cdf(nz)),
        -0.5 * nz * nz - log(-nz) - 0.9189385332046727
            + log1p(-1.0 * iz2_neg + 2.5 * iz2_neg * iz2_neg)
    )
    potential(weights) += y[n] * lp_pos + (1.0 - y[n]) * lp_neg
}
}
";
    let reg = numenomics_syntax::ModuleRegistry::new();
    let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
    let n = 24usize;
    let p = 5usize;
    let mut x = Vec::with_capacity(n * p);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        for j in 0..p {
            let v = if j + 1 == p {
                1.0
            } else {
                ((i as f64) * 0.43 + (j as f64) * 1.17).sin() * 1.5
            };
            x.push(v);
        }
        y.push(if i % 3 == 0 { 1.0 } else { 0.0 });
    }
    let x_ref = x.clone();
    let y_ref = y.clone();
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_reals("X", x)
        .with_reals("y", y);
    let plan = crate::compile_plan_with_data(&model, crate::CompileOptions::default(), &bound)
        .expect("compile_plan");
    let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
    let mg = post
        .build_model_graph(&bound, "num")
        .expect("build_model_graph");
    assert_eq!(mg.lift_level, numenomics_ir::LiftLevel::L2);
    assert!(
        !mg.graph.has_opaque(),
        "probit potential with normal_cdf/select must not emit OpaqueLeaf"
    );
    let cd = mg.compile_density().expect("compile_density");
    let cb = cd.cond_branch_summary();
    assert_eq!(
        cb.batch_count, 2,
        "expected active + zero-scale batches: {cb:?}"
    );
    assert_eq!(cb.max_batch_lanes, n);
    assert_eq!(cb.select_batch_count, 0);

    let ref_data = numenomics_ref::DataEnv::default()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_reals("X", x_ref)
        .with_reals("y", y_ref);
    let ref_interp = numenomics_ref::RefInterpreter::new(&model);
    let eval_ref = |qv: &[f64]| -> f64 {
        let params = numenomics_ref::ParamEnv::default().with_reals("weights", qv.to_vec());
        match ref_interp.eval_log_density(&ref_data, &params) {
            numenomics_model::Outcome::Finite(v) => v,
            other => panic!("unexpected RefInterpreter outcome: {other:?}"),
        }
    };
    let mut dsc = numenomics_ir::DensityScratch::default();
    let mut rsc = crate::ReducedScratch::default();
    let dim = post.layout.total_dim;
    assert_eq!(dim, p);

    for (label, q) in [
        ("interior_all_then", vec![0.2, -0.3, 0.15, -0.1, 0.05]),
        ("mixed_then_else_tails", vec![15.0, -14.0, 12.0, -11.0, 4.0]),
    ] {
        let mut g_cd = vec![0.0; dim];
        let lp_cd = cd.log_density_grad(&q, &mut g_cd, &mut dsc);
        let mut g_red = vec![0.0; dim];
        let lp_red = match post.eval_value_grad(&q, &mut g_red, &mut rsc) {
            numenomics_model::Outcome::Finite(v) => v,
            other => panic!("{label}: unexpected ReducedPosterior outcome {other:?}"),
        };
        let lp_ref = eval_ref(&q);
        assert!(
            (lp_cd - lp_red).abs() < 1e-10,
            "{label}: lp_cd={lp_cd} vs lp_red={lp_red}"
        );
        assert!(
            (lp_cd - lp_ref).abs() < 1e-10,
            "{label}: lp_cd={lp_cd} vs lp_ref={lp_ref}"
        );
        for j in 0..dim {
            assert!(
                (g_cd[j] - g_red[j]).abs() < 1e-10,
                "{label}[{j}]: g_cd={} vs g_red={}",
                g_cd[j],
                g_red[j]
            );
            // Central finite-difference check on `RefInterpreter`.
            let eps = 1e-6;
            let (mut qp, mut qm) = (q.clone(), q.clone());
            qp[j] += eps;
            qm[j] -= eps;
            let fd = (eval_ref(&qp) - eval_ref(&qm)) / (2.0 * eps);
            let scale = fd.abs().max(1.0);
            assert!(
                (g_cd[j] - fd).abs() < 1e-6 * scale,
                "{label}[{j}]: g_cd={} vs fd={fd}",
                g_cd[j]
            );
        }
    }

    // Extreme input triggering overflow in asymptotic tail MUST reject cleanly (including
    // on `scale == 0.0` complement lanes).
    let q_ovf = vec![1e200; dim];
    let mut g_ovf = vec![0.0; dim];
    let lp_ovf = cd.log_density_grad(&q_ovf, &mut g_ovf, &mut dsc);
    assert!(!lp_ovf.is_finite(), "overflow must reject: {lp_ovf}");
    assert!(!matches!(
        post.eval_value_grad(&q_ovf, &mut g_ovf, &mut rsc),
        numenomics_model::Outcome::Finite(_)
    ));
}

#[test]
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
fn scan_all_stochastic_volatility_and_nonlinear_recurrence_compile_to_l2_with_exact_parity() {
    let reg = numenomics_syntax::ModuleRegistry::new();

    // 1. Stationary AR(1) stochastic volatility with T = 40 (> old len=8 opaque cliff).
    let sv_src = r"
model sv_scan_l2[seq T](y: real[T]) {
mu ~ normal(0, 2)
phi_unit: unit ~ beta(18, 2)
sigma: positive ~ exponential(2)
h_std: real[T] ~ normal(0, 1)
phi = 2 * phi_unit - 1
h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
h = scan_all t in T init h0 with |prev| {
    select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
}
plate t in T {
    observe y[t] ~ normal(0, exp(0.5 * h[t]))
}
}
";
    let t_sv = 40usize;
    let y_sv: Vec<f64> = (0..t_sv).map(|i| ((i as f64) * 0.37).sin() * 1.1).collect();
    let y_sv_ref = y_sv.clone();
    let sv_bound = BoundData::new().with_dim("T", t_sv).with_reals("y", y_sv);
    let sv_model = numenomics_syntax::compile_source(sv_src, &reg, None).expect("compile sv");
    let sv_plan =
        crate::compile_plan_with_data(&sv_model, crate::CompileOptions::default(), &sv_bound)
            .expect("plan sv");
    let sv_post = crate::ReducedPosterior::bind(sv_plan, &sv_bound).expect("bind sv");
    let sv_mg = sv_post.build_model_graph(&sv_bound, "num").expect("mg sv");
    assert_eq!(sv_mg.lift_level, numenomics_ir::LiftLevel::L2);
    assert!(!sv_mg.graph.has_opaque());
    assert!(
        sv_mg.sv_tridiag_transport.is_some(),
        "SV tridiag transport must remain active after L2 scan_all lowering"
    );
    let sv_cd = sv_mg.compile_density().expect("compile_density sv");
    let sv_ref_data = numenomics_ref::DataEnv::default()
        .with_dim("T", t_sv)
        .with_reals("y", y_sv_ref);
    let sv_ref = numenomics_ref::RefInterpreter::new(&sv_model);

    let dim_sv = sv_post.layout.total_dim;
    let q_sv: Vec<f64> = (0..dim_sv)
        .map(|i| 0.15 * ((i as f64) * 0.23).cos())
        .collect();
    let mut g_cd = vec![0.0; dim_sv];
    let mut g_red = vec![0.0; dim_sv];
    let mut dsc = numenomics_ir::DensityScratch::default();
    let mut rsc = crate::ReducedScratch::default();
    let lp_cd = sv_cd.log_density_grad(&q_sv, &mut g_cd, &mut dsc);
    let lp_red = match sv_post.eval_value_grad(&q_sv, &mut g_red, &mut rsc) {
        numenomics_model::Outcome::Finite(v) => v,
        other => panic!("unexpected sv ReducedPosterior outcome: {other:?}"),
    };
    let phi_u = q_sv[1];
    let phi_unit = 1.0 / (1.0 + (-phi_u).exp());
    let sigma_u = q_sv[2];
    let sigma = sigma_u.exp();
    let sv_jac = phi_unit.ln() + (1.0 - phi_unit).ln() + sigma_u;
    let sv_params = numenomics_ref::ParamEnv::default()
        .with_real("mu", q_sv[0])
        .with_real("phi_unit", phi_unit)
        .with_real("sigma", sigma)
        .with_reals("h_std", q_sv[3..].to_vec());
    let lp_ref = match sv_ref.eval_log_density(&sv_ref_data, &sv_params) {
        numenomics_model::Outcome::Finite(v) => v + sv_jac,
        other => panic!("unexpected sv RefInterpreter outcome: {other:?}"),
    };
    assert!(
        (lp_cd - lp_red).abs() < 1e-10,
        "sv lp_cd={lp_cd} vs lp_red={lp_red}"
    );
    assert!(
        (lp_cd - lp_ref).abs() < 1e-10,
        "sv lp_cd={lp_cd} vs lp_ref={lp_ref}"
    );
    for j in 0..dim_sv {
        assert!(
            (g_cd[j] - g_red[j]).abs() < 1e-10,
            "sv grad[{j}]: cd={} vs red={}",
            g_cd[j],
            g_red[j]
        );
    }

    // 2. General nonlinear stateful `scan_all` (T = 24, no SV transport).
    let nl_src = r"
model nonlinear_scan_l2[seq T](y: real[T]) {
alpha ~ normal(0, 1)
eps: real[T] ~ normal(0, 1)
s0 = alpha + 0.5 * eps[0]
s = scan_all t in T init s0 with |prev| {
    select(t == 0, s0, 0.6 * prev + 0.25 * tanh(prev) + 0.4 * eps[t])
}
plate t in T {
    observe y[t] ~ normal(s[t], 0.8)
}
}
";
    let t_nl = 24usize;
    let y_nl: Vec<f64> = (0..t_nl).map(|i| ((i as f64) * 0.51).sin()).collect();
    let y_nl_ref = y_nl.clone();
    let nl_bound = BoundData::new().with_dim("T", t_nl).with_reals("y", y_nl);
    let nl_model = numenomics_syntax::compile_source(nl_src, &reg, None).expect("compile nl");
    let nl_plan =
        crate::compile_plan_with_data(&nl_model, crate::CompileOptions::default(), &nl_bound)
            .expect("plan nl");
    let nl_post = crate::ReducedPosterior::bind(nl_plan, &nl_bound).expect("bind nl");
    let nl_mg = nl_post.build_model_graph(&nl_bound, "num").expect("mg nl");
    assert_eq!(nl_mg.lift_level, numenomics_ir::LiftLevel::L2);
    assert!(!nl_mg.graph.has_opaque());
    assert!(nl_mg.sv_tridiag_transport.is_none());
    let nl_cd = nl_mg.compile_density().expect("compile_density nl");
    let nl_ref_data = numenomics_ref::DataEnv::default()
        .with_dim("T", t_nl)
        .with_reals("y", y_nl_ref);
    let nl_ref = numenomics_ref::RefInterpreter::new(&nl_model);

    let dim_nl = nl_post.layout.total_dim;
    let q_nl: Vec<f64> = (0..dim_nl)
        .map(|i| 0.2 * ((i as f64) * 0.41).sin())
        .collect();
    let mut g_nl_cd = vec![0.0; dim_nl];
    let mut g_nl_red = vec![0.0; dim_nl];
    let lp_nl_cd = nl_cd.log_density_grad(&q_nl, &mut g_nl_cd, &mut dsc);
    let lp_nl_red = match nl_post.eval_value_grad(&q_nl, &mut g_nl_red, &mut rsc) {
        numenomics_model::Outcome::Finite(v) => v,
        other => panic!("unexpected nl ReducedPosterior outcome: {other:?}"),
    };
    let nl_params = numenomics_ref::ParamEnv::default()
        .with_real("alpha", q_nl[0])
        .with_reals("eps", q_nl[1..].to_vec());
    let lp_nl_ref = match nl_ref.eval_log_density(&nl_ref_data, &nl_params) {
        numenomics_model::Outcome::Finite(v) => v,
        other => panic!("unexpected nl RefInterpreter outcome: {other:?}"),
    };
    assert!(
        (lp_nl_cd - lp_nl_red).abs() < 1e-10,
        "nl lp_cd={lp_nl_cd} vs lp_red={lp_nl_red}"
    );
    assert!(
        (lp_nl_cd - lp_nl_ref).abs() < 1e-10,
        "nl lp_cd={lp_nl_cd} vs lp_ref={lp_nl_ref}"
    );
    for j in 0..dim_nl {
        assert!(
            (g_nl_cd[j] - g_nl_red[j]).abs() < 1e-10,
            "nl grad[{j}]: cd={} vs red={}",
            g_nl_cd[j],
            g_nl_red[j]
        );
    }
}

#[test]
fn oversized_scan_all_and_unsupported_potential_fail_closed() {
    let reg = numenomics_syntax::ModuleRegistry::new();

    // 1. Stateful `scan_all` exceeding `MAX_STATEFUL_SCAN_STEPS = 512` MUST fail closed
    //    to `OpaqueLeaf` (never silently dropped or OOM).
    let big_scan_src = r"
model big_scan_fail_closed[seq T](y: real[T]) {
eps: real[T] ~ normal(0, 1)
s0 = eps[0]
s = scan_all t in T init s0 with |prev| {
    select(t == 0, s0, 0.7 * prev + eps[t])
}
plate t in T {
    observe y[t] ~ normal(s[t], 1.0)
}
}
";
    let t_big = 540usize;
    let bound_big = BoundData::new()
        .with_dim("T", t_big)
        .with_reals("y", vec![0.1; t_big]);
    let model_big =
        numenomics_syntax::compile_source(big_scan_src, &reg, None).expect("compile big");
    let plan_big =
        crate::compile_plan_with_data(&model_big, crate::CompileOptions::default(), &bound_big)
            .expect("plan big");
    let post_big = crate::ReducedPosterior::bind(plan_big, &bound_big).expect("bind big");
    let mg_big = post_big
        .build_model_graph(&bound_big, "num")
        .expect("mg big");
    assert!(
        mg_big.graph.has_opaque(),
        "oversized stateful scan_all must emit OpaqueLeaf"
    );
    assert!(
        mg_big.compile_density().is_err(),
        "oversized stateful scan_all must fail compile_density closed"
    );

    // 2. Unsupported opaque `potential` (`normal_lpdf` with unconstrained sign-free scale)
    //    MUST fail closed (`compile_density().is_err()`).
    let unc_pot_src = r"
model unc_pot_fail_closed {
x ~ normal(0, 1)
s ~ normal(1, 0.5)
potential(x) += normal_lpdf(0.5, x, s)
}
";
    let model_unc =
        numenomics_syntax::compile_source(unc_pot_src, &reg, None).expect("compile unc");
    let bound_empty = BoundData::new();
    let plan_unc =
        crate::compile_plan(&model_unc, crate::CompileOptions::default()).expect("plan unc");
    let post_unc = crate::ReducedPosterior::bind(plan_unc, &bound_empty).expect("bind unc");
    let mg_unc = post_unc
        .build_model_graph(&bound_empty, "num")
        .expect("mg unc");
    assert!(
        mg_unc.compile_density().is_err(),
        "unconstrained-scale potential must fail compile_density closed"
    );
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::similar_names)]
fn coalesced_normal_scan_handles_extreme_matched_scales_1e_neg200_and_1e200() {
    // Astra R1 P1 #1: `try_lower_plated_varying_scale_normal_factor` must standardize
    // `(y - mu) / sigma` BEFORE squaring so matched extreme scales `y = sigma = 1e-200`
    // and `y = sigma = 1e200` neither underflow nor overflow `diff^2`.
    let reg = numenomics_syntax::ModuleRegistry::new();
    let src = r"
model extreme_scale_scan[seq T](y: real[T]) {
mu ~ normal(0, 10000)
h_std: real[T] ~ normal(0, 1)
h0 = mu + 0.01 * h_std[0]
h = scan_all t in T init h0 with |prev| {
    select(t == 0, h0, mu + 0.5 * (prev - mu) + 0.01 * h_std[t])
}
plate t in T {
    observe y[t] ~ normal(0, exp(0.5 * h[t]))
}
}
";
    let t_len = 24usize;
    let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
    let log10_200 = 200.0 * std::f64::consts::LN_10;

    for (label, y_val, mu_val) in [
        ("tiny_1e_neg200", 1e-200_f64, -2.0 * log10_200),
        ("huge_1e200", 1e200_f64, 2.0 * log10_200),
    ] {
        let y_vec = vec![y_val; t_len];
        let bound = BoundData::new()
            .with_dim("T", t_len)
            .with_reals("y", y_vec.clone());
        let plan = crate::compile_plan_with_data(&model, crate::CompileOptions::default(), &bound)
            .expect("plan");
        let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
        let mg = post.build_model_graph(&bound, "num").expect("mg");
        assert_eq!(mg.lift_level, numenomics_ir::LiftLevel::L2);
        assert!(!mg.graph.has_opaque());
        let cd = mg.compile_density().expect("compile_density");

        let dim = post.layout.total_dim;
        let mut q = vec![0.0_f64; dim];
        q[0] = mu_val;

        let mut dsc = numenomics_ir::DensityScratch::default();
        let mut g_cd = vec![0.0; dim];
        let lp_cd = cd.log_density_grad(&q, &mut g_cd, &mut dsc);

        let ref_data = numenomics_ref::DataEnv::default()
            .with_dim("T", t_len)
            .with_reals("y", y_vec);
        let ref_interp = numenomics_ref::RefInterpreter::new(&model);
        let eval_ref = |qv: &[f64]| -> f64 {
            let params = numenomics_ref::ParamEnv::default()
                .with_real("mu", qv[0])
                .with_reals("h_std", qv[1..].to_vec());
            match ref_interp.eval_log_density(&ref_data, &params) {
                numenomics_model::Outcome::Finite(v) => v,
                other => panic!("{label}: unexpected RefInterpreter outcome: {other:?}"),
            }
        };
        let lp_ref = eval_ref(&q);
        assert!(
            lp_cd.is_finite() && (lp_cd - lp_ref).abs() < 1e-8 * lp_ref.abs().max(1.0),
            "{label}: lp_cd={lp_cd} vs lp_ref={lp_ref}"
        );

        // At `y == sigma = exp(0.5 * mu)` with `h_std == 0`, each likelihood term has
        // `z = 1` so `d/d(mu) [-0.5*mu - 0.5*z^2] = -0.5 + 0.5*1^2 = 0.0`, leaving only
        // the prior gradient `-mu / 10000^2`!
        let expected_dmu = -mu_val / (10000.0 * 10000.0);
        assert!(
            (g_cd[0] - expected_dmu).abs() < 1e-9,
            "{label}: d/d(mu)={:.12e} vs expected={expected_dmu:.12e}",
            g_cd[0]
        );
        // Also verify `d/d(h_std[0])` against central finite differences on `RefInterpreter`.
        let eps = 1e-6;
        for j in [0usize, 1, t_len] {
            let (mut qp, mut qm) = (q.clone(), q.clone());
            qp[j] += eps;
            qm[j] -= eps;
            let fd = (eval_ref(&qp) - eval_ref(&qm)) / (2.0 * eps);
            assert!(
                (g_cd[j] - fd).abs() < 1e-5 * fd.abs().max(1.0),
                "{label}[{j}]: g_cd={} vs fd={fd}",
                g_cd[j]
            );
        }
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn batched_log_normal_cdf_preserves_ieee_subnormal_tails() {
    // Astra R1 P1 #2: unbounded / `lb < -37` batched `log(normal_cdf(x))` (>= 8 lanes,
    // including zero-scaled complementary arms) must preserve representable IEEE subnormal
    // tails (`x = -38.4`, `-38.0`) instead of flushing `< -708` to `0.0` via `vmath::exp`,
    // while still rejecting underflow (`x = -40.0`).
    let reg = numenomics_syntax::ModuleRegistry::new();
    let src = r"
model batched_subnormal_cdf[N](y: real[N]) {
z: real[N] ~ normal(0, 100)
plate n in N {
    zn = z[n]
    lp_pos = select(zn >= -50.0, log(normal_cdf(zn)), -1000.0)
    lp_neg = select(zn >= -50.0, log(normal_cdf(zn)), -1000.0)
    potential(z) += y[n] * lp_pos + (1.0 - y[n]) * lp_neg
}
}
";
    let n = 10usize; // >= 8 lanes exercises the batched vector path
    let y_vec: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("y", y_vec.clone());
    let plan = crate::compile_plan_with_data(&model, crate::CompileOptions::default(), &bound)
        .expect("plan");
    let post = crate::ReducedPosterior::bind(plan, &bound).expect("bind");
    let mg = post.build_model_graph(&bound, "num").expect("mg");
    assert_eq!(mg.lift_level, numenomics_ir::LiftLevel::L2);
    assert!(!mg.graph.has_opaque());
    let cd = mg.compile_density().expect("compile_density");
    assert!(cd.cond_branch_summary().batch_count >= 1);

    let ref_data = numenomics_ref::DataEnv::default()
        .with_dim("N", n)
        .with_reals("y", y_vec);
    let ref_interp = numenomics_ref::RefInterpreter::new(&model);
    let mut dsc = numenomics_ir::DensityScratch::default();

    for x in [-40.0_f64, -38.4, -38.0, -37.01, -37.0, -36.99, 0.0, 40.0] {
        let q = vec![x; n];
        let mut g_cd = vec![0.0; n];
        let lp_cd = cd.log_density_grad(&q, &mut g_cd, &mut dsc);
        let params = numenomics_ref::ParamEnv::default().with_reals("z", q.clone());
        let ref_out = ref_interp.eval_log_density(&ref_data, &params);
        match ref_out {
            numenomics_model::Outcome::Finite(lp_ref) => {
                assert!(
                    lp_cd.is_finite(),
                    "x={x}: CompiledDensity rejected finite RefInterpreter point (lp_ref={lp_ref})"
                );
                // Subnormal `exp(normal_lcdf(-38.4))` has ~4-bit mantissa quantization
                // (`~0.027` per lane) in `RefInterpreter`'s `log(exp(lcdf))`, while smooth
                // `normal_lcdf(x)` is exact to `< 1e-7` everywhere else.
                let tol = if x < -38.0 { 0.05 * n as f64 } else { 1e-7 };
                assert!(
                    (lp_cd - lp_ref).abs() < tol,
                    "x={x}: lp_cd={lp_cd} vs lp_ref={lp_ref} (tol={tol})"
                );
                let mut g_fg = vec![0.0; n];
                let lp_fg = mg
                    .graph
                    .eval_log_density_grad(&q, &mut g_fg)
                    .expect("fg eval");
                assert!(
                    (lp_cd - lp_fg).abs() < 1e-10,
                    "x={x}: cd={lp_cd} fg={lp_fg}"
                );
                for j in 0..n {
                    assert!(
                        (g_cd[j] - g_fg[j]).abs() < 1e-10,
                        "x={x} grad[{j}]: cd={} fg={}",
                        g_cd[j],
                        g_fg[j]
                    );
                }
            }
            _ => {
                assert!(
                    !lp_cd.is_finite(),
                    "x={x}: CompiledDensity accepted non-finite RefInterpreter point (lp_cd={lp_cd})"
                );
            }
        }
    }
}

#[test]
fn expr_dag_within_budget_tracks_max_depth_on_shared_subtree() {
    // Astra R1 P2 #6: a shared subtree `S` reachable via both a short path (depth 1 + 3 = 4)
    // and a deep path (depth 1 + 5 + 3 = 9) MUST report max depth 9 regardless of child order.
    let mut s = Expr::slot(0);
    for _ in 0..3 {
        s = s.sigmoid(); // height 3, 4 distinct nodes
    }
    let mut deep = s.clone();
    for _ in 0..5 {
        deep = -deep; // height 8, +5 distinct nodes
    }
    // `s.clone()` shares its inner `Arc` child (height 2, 3 nodes) while creating a distinct
    // outer `Arc` in each parent, yielding 3 + 1 + 1 + 5 + 1 = 11 distinct DAG nodes (vs 15
    // expanded tree nodes) and exact max path depth 9.
    let root_short_left = s.clone() + deep.clone();
    let root_short_right = deep + s;

    for root in [&root_short_left, &root_short_right] {
        assert!(
            !expr_dag_within_budget(root, 100, 8),
            "depth 9 DAG must exceed max_depth=8"
        );
        assert!(
            expr_dag_within_budget(root, 100, 9),
            "depth 9 DAG must fit max_depth=9"
        );
        assert!(
            !expr_dag_within_budget(root, 10, 100),
            "11-node DAG must exceed max_nodes=10"
        );
        assert!(
            expr_dag_within_budget(root, 11, 100),
            "11-node DAG must fit max_nodes=11"
        );
    }
}

#[test]
fn build_native_model_graph_guards_dynamic_k_lt_2_without_div_by_zero() {
    // Astra R1 P1 #3: data-independent `HelmertZeroMean` compiled with dynamic `K` alongside
    // a surviving scalar parameter MUST return `None` cleanly (no division-by-zero panic) when
    // lifted against `K = 0` or `K = 1`.
    let src = r"
model hzm_dyn_mg[K](y: real[K]) {
mu ~ normal(0, 2)
u: real[K] ~ normal(0, 1)
u_c = u - mean(u)
plate k in K {
    observe y[k] ~ normal(mu + u_c[k], 1)
}
}
";
    let reg = numenomics_syntax::ModuleRegistry::new();
    let model = numenomics_syntax::compile_source(src, &reg, None).expect("compile");
    let plan = crate::compile_plan(&model, crate::CompileOptions::default()).expect("compile_plan");
    assert_eq!(plan.helmert_zero_means.len(), 1);

    let bound_k0 = BoundData::new().with_dim("K", 0).with_reals("y", vec![]);
    assert!(
        build_native_model_graph(&plan, &bound_k0, "num", 1).is_none(),
        "build_native_model_graph MUST bail out cleanly for HelmertZeroMean at K=0"
    );
    let bound_k1 = BoundData::new().with_dim("K", 1).with_reals("y", vec![0.2]);
    assert!(
        build_native_model_graph(&plan, &bound_k1, "num", 1).is_none(),
        "build_native_model_graph MUST bail out cleanly for HelmertZeroMean at K=1"
    );

    // Also guard a direct `zero_sum[K]` parameter with `K = 0` alongside a surviving scalar
    // parameter so `BijectorKind::ZeroSum` never panics on `c_len / k_dim`.
    let zs_src = r"
model zs_empty_mg[K](y: real) {
mu ~ normal(0, 2)
z: zero_sum[K] ~ normal(0, 1)
observe y ~ normal(mu, 1)
}
";
    let zs_model = numenomics_syntax::compile_source(zs_src, &reg, None).expect("compile zs");
    let zs_plan =
        crate::compile_plan(&zs_model, crate::CompileOptions::default()).expect("compile zs plan");
    let zs_bound = BoundData::new().with_dim("K", 0).with_reals("y", vec![0.5]);
    let _ = build_native_model_graph(&zs_plan, &zs_bound, "num", 1);
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn compiled_density_4wide_parity_for_scan_all_and_cond_branch_normal_lcdf() {
    let reg = numenomics_syntax::ModuleRegistry::new();

    // 1. Stateful `scan_all` L2 model compiled to `CompiledDensity`.
    let nl_src = r"
model nonlinear_scan_4wide[seq T](y: real[T]) {
alpha ~ normal(0, 1)
eps: real[T] ~ normal(0, 1)
s0 = alpha + 0.5 * eps[0]
s = scan_all t in T init s0 with |prev| {
    select(t == 0, s0, 0.6 * prev + 0.25 * tanh(prev) + 0.4 * eps[t])
}
plate t in T {
    observe y[t] ~ normal(s[t], 0.8)
}
}
";
    let t_nl = 16usize;
    let y_nl: Vec<f64> = (0..t_nl).map(|i| ((i as f64) * 0.51).sin()).collect();
    let nl_bound = BoundData::new().with_dim("T", t_nl).with_reals("y", y_nl);
    let nl_model = numenomics_syntax::compile_source(nl_src, &reg, None).expect("compile nl");
    let nl_plan =
        crate::compile_plan_with_data(&nl_model, crate::CompileOptions::default(), &nl_bound)
            .expect("plan nl");
    let nl_post = crate::ReducedPosterior::bind(nl_plan, &nl_bound).expect("bind nl");
    let nl_mg = nl_post.build_model_graph(&nl_bound, "num").expect("mg nl");
    let nl_cd = nl_mg.compile_density().expect("compile_density nl");
    assert!(
        nl_cd.supports_native_4wide(),
        "scan_all L2 model should execute on the native 4-wide path"
    );

    let dim = nl_cd.dim();
    let mut theta4 = vec![[0.0_f64; 4]; dim];
    for (j, row) in theta4.iter_mut().enumerate() {
        for (w, val) in row.iter_mut().enumerate() {
            *val = 0.25 * (((j * 4 + w + 1) as f64) * 0.37).sin();
        }
    }
    let mut sc1 = numenomics_ir::DensityScratch::default();
    let mut sc4 = numenomics_ir::DensityScratch4Wide::default();
    let mut grad4 = vec![[0.0_f64; 4]; dim];
    let lp4 = nl_cd.log_density_grad_4wide(&theta4, &mut grad4, &mut sc4);
    let lp4_v = nl_cd.log_density_4wide(&theta4, &mut sc4);
    let mut theta1 = vec![0.0_f64; dim];
    let mut grad1 = vec![0.0_f64; dim];
    for w in 0..4 {
        for j in 0..dim {
            theta1[j] = theta4[j][w];
        }
        let lp1 = nl_cd.log_density_grad(&theta1, &mut grad1, &mut sc1);
        assert!(
            (lp4[w] - lp1).abs() <= 1e-12 * lp1.abs().max(1.0),
            "scan_all lane {w} lp mismatch: 4wide={} vs scalar={lp1}",
            lp4[w]
        );
        assert!(
            (lp4_v[w] - lp1).abs() <= 1e-12 * lp1.abs().max(1.0),
            "scan_all lane {w} lp_v mismatch"
        );
        for j in 0..dim {
            assert!(
                (grad4[j][w] - grad1[j]).abs() <= 1e-12 * grad1[j].abs().max(1.0),
                "scan_all lane {w} grad[{j}] mismatch: {} vs {}",
                grad4[j][w],
                grad1[j]
            );
        }
    }

    // 2. Plated probit `CondBranchExpression` (`log(normal_cdf)` fast arm + asymptotic else).
    let probit_src = r"
model probit_cb_4wide[N](x: real[N], y: real[N]) {
a ~ normal(0, 2)
b ~ normal(0, 2)
plate i in N {
    eta = a + b * x[i]
    neta = -eta
    lp_pos = select(eta >= -20.0, log(normal_cdf(eta)), -0.5 * eta * eta - log(-eta))
    lp_neg = select(neta >= -20.0, log(normal_cdf(neta)), -0.5 * neta * neta - log(-neta))
    potential(a, b) += y[i] * lp_pos + (1.0 - y[i]) * lp_neg
}
}
";
    let n_obs = 12usize;
    let x_obs: Vec<f64> = (0..n_obs).map(|i| -1.5 + 0.3 * (i as f64)).collect();
    let y_obs: Vec<f64> = (0..n_obs)
        .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
        .collect();
    let p_bound = BoundData::new()
        .with_dim("N", n_obs)
        .with_reals("x", x_obs)
        .with_reals("y", y_obs);
    let p_model =
        numenomics_syntax::compile_source(probit_src, &reg, None).expect("compile probit");
    let p_plan =
        crate::compile_plan_with_data(&p_model, crate::CompileOptions::default(), &p_bound)
            .expect("plan probit");
    let p_post = crate::ReducedPosterior::bind(p_plan, &p_bound).expect("bind probit");
    let p_mg = p_post
        .build_model_graph(&p_bound, "num")
        .expect("mg probit");
    let p_cd = p_mg.compile_density().expect("compile_density probit");
    let p_theta4 = [[-25.0, 0.2, 25.0, -0.5], [1.0, 0.8, 1.0, -1.2]];
    let mut p_grad4 = vec![[0.0_f64; 4]; 2];
    let p_lp4 = p_cd.log_density_grad_4wide(&p_theta4, &mut p_grad4, &mut sc4);
    let p_lp4_v = p_cd.log_density_4wide(&p_theta4, &mut sc4);
    for w in 0..4 {
        let th = [p_theta4[0][w], p_theta4[1][w]];
        let mut g1 = [0.0; 2];
        let lp1 = p_cd.log_density_grad(&th, &mut g1, &mut sc1);
        assert!(
            (p_lp4[w] - lp1).abs() <= 1e-12 * lp1.abs().max(1.0),
            "probit CondBranch lane {w} lp mismatch: {} vs {lp1}",
            p_lp4[w]
        );
        assert!(
            (p_lp4_v[w] - lp1).abs() <= 1e-12 * lp1.abs().max(1.0),
            "probit CondBranch lane {w} lp_v mismatch"
        );
        for j in 0..2 {
            assert!(
                (p_grad4[j][w] - g1[j]).abs() <= 1e-12 * g1[j].abs().max(1.0),
                "probit CondBranch lane {w} grad[{j}] mismatch: {} vs {}",
                p_grad4[j][w],
                g1[j]
            );
        }
    }
}
