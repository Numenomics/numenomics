//! Integration tests for the PPL-agnostic `ModelGraph` IR, Pass 0 leading affine peeling,
//! `functions_block` execution, smooth `stanlib` additions, `UnOp::Abs`, structural funnel
//! extraction with exact VJP pullback, and Astra §2.1 certified Schur block extraction.

#![allow(clippy::many_single_char_names, clippy::similar_names)]

use numenomics_ir::graph::{Expr, FactorGraph, FactorKind, OpaqueLeafSpec};
use numenomics_ir::interval::Interval;
use numenomics_ir::model_graph::{
    ModelGraph, TapeScratch, apply_funnel_forward, apply_funnel_inverse, apply_funnel_vjp,
};
use numenomics_ir::scalar::{Dual, Jet2, Real};
use numenomics_ir::schema::VarType;
use numenomics_ir::stan_mir::{LiftLevel, LiftOptions, lift_stan_mir, lift_stan_mir_with_options};

fn finite_diff_grad(f: impl Fn(&[f64]) -> f64, x: &[f64], h: f64) -> Vec<f64> {
    let mut g = vec![0.0; x.len()];
    let mut xp = x.to_vec();
    let mut xm = x.to_vec();
    for i in 0..x.len() {
        xp[i] = x[i] + h;
        xm[i] = x[i] - h;
        g[i] = (f(&xp) - f(&xm)) / (2.0 * h);
        xp[i] = x[i];
        xm[i] = x[i];
    }
    g
}

#[test]
fn abs_val_works_across_all_five_real_types() {
    // f64
    assert!(((-3.5_f64).abs_val() - 3.5).abs() < 1e-15);
    assert!(((2.25_f64).abs_val() - 2.25).abs() < 1e-15);
    assert_eq!((0.0_f64).abs_val(), 0.0);

    // Dual<f64>
    let dp = Dual::seed(2.5, 3.0).abs_val();
    assert!((dp.v - 2.5).abs() < 1e-15 && (dp.d - 3.0).abs() < 1e-15);
    let dn = Dual::seed(-2.5, 3.0).abs_val();
    assert!((dn.v - 2.5).abs() < 1e-15 && (dn.d - (-3.0)).abs() < 1e-15);
    let d0 = Dual::seed(0.0, 3.0).abs_val();
    assert_eq!(d0.v, 0.0);
    assert_eq!(d0.d, 0.0);

    // Jet2<f64>
    let jp = Jet2 {
        v: 1.5,
        d: 2.0,
        dd: -4.0,
    }
    .abs_val();
    assert_eq!(jp.v, 1.5);
    assert_eq!(jp.d, 2.0);
    assert_eq!(jp.dd, -4.0);
    let jn = Jet2 {
        v: -1.5,
        d: 2.0,
        dd: -4.0,
    }
    .abs_val();
    assert_eq!(jn.v, 1.5);
    assert_eq!(jn.d, -2.0);
    assert_eq!(jn.dd, 4.0);
    let j0 = Jet2 {
        v: 0.0,
        d: 2.0,
        dd: -4.0,
    }
    .abs_val();
    assert_eq!((j0.v, j0.d, j0.dd), (0.0, 0.0, 0.0));

    // Interval
    assert_eq!(
        Interval::new(1.0, 3.0).unwrap().abs_val(),
        Interval::new(1.0, 3.0).unwrap()
    );
    assert_eq!(
        Interval::new(-4.0, -1.5).unwrap().abs_val(),
        Interval::new(1.5, 4.0).unwrap()
    );
    assert_eq!(
        Interval::new(-2.5, 1.25).unwrap().abs_val(),
        Interval::new(0.0, 2.5).unwrap()
    );
    assert_eq!(
        Interval::new(-0.5, 3.5).unwrap().abs_val(),
        Interval::new(0.0, 3.5).unwrap()
    );

    // Jet2<Interval>
    let ji = Jet2::seed(Interval::new(-3.0, -1.0).unwrap(), Interval::point(2.0)).abs_val();
    assert_eq!(ji.v, Interval::new(1.0, 3.0).unwrap());
    assert_eq!(ji.d, Interval::point(-2.0));
    assert_eq!(ji.dd, Interval::point(0.0));
}

fn horseshoe_mir_with_affine_peel() -> (&'static str, &'static str) {
    // Layout of u (D = 7):
    //   u[0] = log_tau
    //   u[1] = log_c
    //   u[2..5] = log_lambda[0..3]
    //   u[5..8] = beta[0..3]  -> wait: D = 8!
    // Uses functions_block horseshoe_log_scales (with early Return, pi, log2, fmin, fmax,
    // abs, tanh, cosh, dot_self) and leading affine reparameterization u = A * z + b.
    let mir = r"
    ((functions_block
      (((fdrt (ReturnType (UVector)))
        (fdname horseshoe_log_scales)
        (fdsuffix Fun_kind_none)
        (fdargs
         ((AutoDiffable log_tau (UReal))
          (AutoDiffable log_c (UReal))
          (AutoDiffable log_lam (UVector))))
        (fdbody
         (Some
          (Block
           ((Decl (decl_adtype AutoDiffable) (decl_id p) (decl_type (Sized SInt))
             (initialize (Assign (FunApp (StanLib num_elements) ((Var log_lam))))))
            (Decl (decl_adtype AutoDiffable) (decl_id out) (decl_type (Sized (SVector AoS (Var p))))
             (initialize Unassigned))
            (Decl (decl_adtype AutoDiffable) (decl_id c2) (decl_type (Sized SReal))
             (initialize (Assign (FunApp (StanLib exp) ((FunApp (StanLib Times__) ((Lit Real 2.0) (Var log_c))))))))
            (For (loopvar j) (lower (Lit Int 1)) (upper (Var p))
             (body
              (Block
               ((Decl (decl_adtype AutoDiffable) (decl_id l2) (decl_type (Sized SReal))
                 (initialize (Assign (FunApp (StanLib exp)
                  ((FunApp (StanLib Times__) ((Lit Real 2.0)
                    (FunApp (StanLib Plus__) ((Var log_tau) (Indexed (Var log_lam) ((Single (Var j)))))))))))))
                (Assignment ((LVariable out) ((Single (Var j))))
                 (FunApp (StanLib Times__) ((Lit Real 0.5)
                  (FunApp (StanLib log)
                   ((FunApp (StanLib Divide__)
                     ((FunApp (StanLib Times__) ((Var c2) (Var l2)))
                      (FunApp (StanLib Plus__) ((Var c2) (Var l2))))))))))))))
            (Return (Some (Var out)))))))
        (fdloc <opaque>))))
     (input_vars
      ((D <opaque> SInt)
       (A <opaque> (SMatrix AoS (Var D) (Var D)))
       (b <opaque> (SVector AoS (Var D)))))
     (prepare_data
      ((Decl (decl_adtype DataOnly) (decl_id D) (decl_type (Sized SInt)) (initialize Default))
       (Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Var D) (Var D)))) (initialize Default))
       (Decl (decl_adtype DataOnly) (decl_id b) (decl_type (Sized (SVector AoS (Var D)))) (initialize Default))))
     (log_prob
      ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Var D)))) (initialize Unassigned))
       (Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SVector AoS (Var D))))
        (initialize
         (Assign
          (FunApp (StanLib Plus__)
           ((FunApp (StanLib Times__) ((Var A) (Var z)))
            (Var b))))))
       (Decl (decl_adtype AutoDiffable) (decl_id log_tau) (decl_type (Sized SReal))
        (initialize (Assign (Indexed (Var u) ((Single (Lit Int 1)))))))
       (Decl (decl_adtype AutoDiffable) (decl_id log_c) (decl_type (Sized SReal))
        (initialize (Assign (Indexed (Var u) ((Single (Lit Int 2)))))))
       (Decl (decl_adtype AutoDiffable) (decl_id log_lam) (decl_type (Sized (SVector AoS (Lit Int 3))))
        (initialize (Assign (Indexed (Var u) ((Between (Lit Int 3) (Lit Int 5)))))))
       (Decl (decl_adtype AutoDiffable) (decl_id beta) (decl_type (Sized (SVector AoS (Lit Int 3))))
        (initialize (Assign (Indexed (Var u) ((Between (Lit Int 6) (Lit Int 8)))))))
       (Decl (decl_adtype AutoDiffable) (decl_id log_s) (decl_type (Sized (SVector AoS (Lit Int 3))))
        (initialize (Assign (FunApp (UserDefined horseshoe_log_scales Fun_kind_none) ((Var log_tau) (Var log_c) (Var log_lam))))))
       (TargetPE
        (FunApp (StanLib Minus__)
         ((FunApp (StanLib Times__)
           ((Lit Real -0.5)
            (FunApp (StanLib dot_self)
             ((FunApp (StanLib EltDivide__) ((Var beta) (FunApp (StanLib exp) ((Var log_s)))))))))
          (FunApp (StanLib sum) ((Var log_s))))))
       (TargetPE (FunApp (StanLib normal_lpdf) ((Var log_tau) (Lit Real 0.0) (Lit Real 1.0))))
       (TargetPE (FunApp (StanLib normal_lpdf) ((Var log_c) (Lit Real 0.0) (Lit Real 1.0))))
       (TargetPE (FunApp (StanLib normal_lpdf) ((Var log_lam) (Lit Real 0.0) (Lit Real 1.0))))))
     (output_vars
      ((z <opaque> ((out_unconstrained_st (SVector AoS (Var D)))
           (out_constrained_st (SVector AoS (Var D)))
           (out_block Parameters)
           (out_trans Identity))))))
    ";
    let data = r#"{
        "D": 8,
        "A": [
            [2.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.1, 1.5, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.2, -0.4, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.9, 0.2, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -0.2, 1.3, 0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.3, 1.7, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.2, 0.8, 0.1],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 1.4]
        ],
        "b": [0.1, -0.2, 0.3, -0.4, 0.5, -0.1, 0.2, -0.3]
    }"#;
    (mir, data)
}

#[test]
fn horseshoe_mir_peels_affine_extracts_funnels_and_matches_vjp() {
    let (mir, data) = horseshoe_mir_with_affine_peel();

    // Default lift_stan_mir keeps peeling disabled (backward compatible).
    let unpeeled = lift_stan_mir(mir, None, data).unwrap();
    assert_eq!(unpeeled.report.level, LiftLevel::L2);
    assert!(unpeeled.affine_peel.is_none());

    // ModelGraph::from_stan_mir enables Pass 0 peeling.
    let mg = ModelGraph::from_stan_mir(mir, None, data).unwrap();
    assert_eq!(mg.source_ppl, "stan");
    assert_eq!(mg.lift_level, LiftLevel::L2);
    assert_eq!(mg.dim, 8);

    // Verify AffinePeel: A * A_inv = I.
    let peel = mg.affine_peel.as_ref().expect("expected AffinePeel");
    assert_eq!(peel.dim, 8);
    assert_eq!(peel.peeled_var, "u");
    assert!(peel.log_abs_det_a.is_finite());
    for i in 0..8 {
        for j in 0..8 {
            let s: f64 = (0..8)
                .map(|k| peel.matrix_a[i * 8 + k] * peel.matrix_a_inv[k * 8 + j])
                .sum();
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((s - want).abs() < 1e-12, "({i},{j}): {s} vs {want}");
        }
    }

    // All 3 beta coordinates (indices 5, 6, 7) must be extracted as funnel edges.
    let children: Vec<usize> = mg.funnel_edges.iter().map(|e| e.child).collect();
    assert_eq!(children, vec![5, 6, 7]);
    for (idx, e) in mg.funnel_edges.iter().enumerate() {
        assert!(e.loc_expr.is_none());
        assert!(e.parents.contains(&0), "depends on log_tau");
        assert!(e.parents.contains(&1), "depends on log_c");
        assert!(
            e.parents.contains(&(2 + idx)),
            "depends on log_lambda[{idx}]"
        );
    }

    // Roundtrip forward / inverse and exact log-density cancellation:
    // the horseshoe prior pullback equals std_normal(beta_v) (up to 3 * 0.5*ln(2pi)).
    let v = [0.4, -0.3, 0.7, -0.5, 0.2, 1.1, -0.8, 0.6];
    let mut u = vec![0.0; 8];
    let mut v_back = vec![0.0; 8];
    let mut scratch = TapeScratch::default();
    let log_det = mg.funnel_forward(&v, &mut u, &mut scratch);
    let log_det_inv = mg.funnel_inverse(&u, &mut v_back, &mut scratch);
    assert!((log_det - log_det_inv).abs() < 1e-14);
    for (a, b) in v.iter().zip(&v_back) {
        assert!((a - b).abs() < 1e-13);
    }

    let pulled_lp = mg.graph.eval_log_density(&u).unwrap() + log_det;
    let std_normal_beta: f64 = (5..8).map(|i| -0.5 * v[i] * v[i]).sum();
    let parent_priors: f64 = (0..5)
        .map(|i| -0.5 * v[i] * v[i] - 0.5 * (2.0 * core::f64::consts::PI).ln())
        .sum();
    assert!(
        (pulled_lp - (std_normal_beta + parent_priors)).abs() < 1e-12,
        "exact cancellation failed: {pulled_lp} vs {}",
        std_normal_beta + parent_priors
    );

    // Exact VJP pullback vs central finite differences (< 1e-8).
    let mut grad_lp_u = vec![0.0; 8];
    let _ = mg.graph.eval_log_density_grad(&u, &mut grad_lp_u).unwrap();
    let mut grad_v = vec![0.0; 8];
    let mut adj_u = vec![0.0; 8];
    mg.funnel_vjp(&u, &grad_lp_u, &mut grad_v, &mut adj_u, &mut scratch);

    let fd = finite_diff_grad(
        |vv| {
            let mut uu = vec![0.0; 8];
            let mut sc = TapeScratch::default();
            let ld = mg.funnel_forward(vv, &mut uu, &mut sc);
            mg.graph.eval_log_density(&uu).unwrap() + ld
        },
        &v,
        1e-6,
    );
    for i in 0..8 {
        assert!(
            (grad_v[i] - fd[i]).abs() < 1e-8,
            "VJP mismatch at {i}: {} vs {}",
            grad_v[i],
            fd[i]
        );
    }
}

#[test]
fn affine_peel_rejects_when_z_used_after_or_singular() {
    let mir_used = r"
    ((functions_block ())
     (input_vars ((A <opaque> (SMatrix AoS (Lit Int 2) (Lit Int 2)))))
     (prepare_data ((Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Lit Int 2) (Lit Int 2)))) (initialize Default))))
     (log_prob
      ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Lit Int 2)))) (initialize Unassigned))
       (Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SVector AoS (Lit Int 2))))
        (initialize (Assign (FunApp (StanLib Times__) ((Var A) (Var z))))))
       (TargetPE (FunApp (StanLib normal_lpdf) ((Var u) (Lit Real 0.0) (Lit Real 1.0))))
       (TargetPE (FunApp (StanLib normal_lpdf) ((Var z) (Lit Real 0.0) (Lit Real 1.0))))))
     (output_vars
      ((z <opaque> ((out_unconstrained_st (SVector AoS (Lit Int 2)))
           (out_constrained_st (SVector AoS (Lit Int 2)))
           (out_block Parameters)
           (out_trans Identity))))))
    ";
    let m = lift_stan_mir_with_options(
        mir_used,
        None,
        r#"{"A": [[2.0, 0.0], [0.0, 3.0]]}"#,
        LiftOptions {
            peel_leading_affine: true,
        },
    )
    .unwrap();
    assert!(m.affine_peel.is_none(), "must not peel if z is reused");

    let mir_singular = r"
    ((functions_block ())
     (input_vars ((A <opaque> (SMatrix AoS (Lit Int 2) (Lit Int 2)))))
     (prepare_data ((Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Lit Int 2) (Lit Int 2)))) (initialize Default))))
     (log_prob
      ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Lit Int 2)))) (initialize Unassigned))
       (Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SVector AoS (Lit Int 2))))
        (initialize (Assign (FunApp (StanLib Times__) ((Var A) (Var z))))))
       (TargetPE (FunApp (StanLib normal_lpdf) ((Var u) (Lit Real 0.0) (Lit Real 1.0))))))
     (output_vars
      ((z <opaque> ((out_unconstrained_st (SVector AoS (Lit Int 2)))
           (out_constrained_st (SVector AoS (Lit Int 2)))
           (out_block Parameters)
           (out_trans Identity))))))
    ";
    let ms = lift_stan_mir_with_options(
        mir_singular,
        None,
        r#"{"A": [[1.0, 2.0], [2.0, 4.0]]}"#,
        LiftOptions {
            peel_leading_affine: true,
        },
    )
    .unwrap();
    assert!(ms.affine_peel.is_none(), "must not peel singular A");
}

#[test]
fn bivariate_cholesky_dyadic_pair_extracts_chained_funnel_dag() {
    // Slots: 0 = log_s0, 1 = log_s1, 2 = z_rho, 3 = y0, 4 = y1.
    // rho = tanh(z_rho), sech(z_rho) = 1/cosh(z_rho) = sqrt(1 - rho^2).
    // lp = -0.5 * (y0 / s0)^2 - log_s0
    //      -0.5 * ((y1 / s1 - rho * y0 / s0) * cosh(z_rho))^2 - log_s1 + log_cosh
    let mut g = FactorGraph::new();
    let ls0 = g
        .add_block("log_s0", VarType::Continuous, &[], false)
        .unwrap();
    let ls1 = g
        .add_block("log_s1", VarType::Continuous, &[], false)
        .unwrap();
    let zr = g
        .add_block("z_rho", VarType::Continuous, &[], false)
        .unwrap();
    let y0 = g.add_block("y0", VarType::Continuous, &[], false).unwrap();
    let y1 = g.add_block("y1", VarType::Continuous, &[], false).unwrap();

    let s0 = g.var(ls0, 0).exp();
    let s1 = g.var(ls1, 0).exp();
    let z = g.var(zr, 0);
    let rho = Expr::c(2.0) * (Expr::c(2.0) * z.clone()).sigmoid() - Expr::c(1.0);
    let log_cosh = (Expr::c(2.0) * z.clone()).softplus() - z - Expr::c(core::f64::consts::LN_2);
    let cosh_z = log_cosh.clone().exp();

    let r0 = g.var(y0, 0) / s0;
    let r1 = (g.var(y1, 0) / s1 - rho * r0.clone()) * cosh_z;
    let lp = Expr::c(-0.5) * r0.square() - g.var(ls0, 0) + Expr::c(-0.5) * r1.square()
        - g.var(ls1, 0)
        + log_cosh;

    g.add_factor("dyadic_prior", FactorKind::Expression, &[lp])
        .unwrap();
    g.add_factor("p_ls0", FactorKind::StdNormal, &[g.var(ls0, 0)])
        .unwrap();
    g.add_factor("p_ls1", FactorKind::StdNormal, &[g.var(ls1, 0)])
        .unwrap();
    g.add_factor("p_zr", FactorKind::StdNormal, &[g.var(zr, 0)])
        .unwrap();

    let mg = ModelGraph::from_factor_graph("manual", g);
    assert_eq!(mg.funnel_edges.len(), 2);
    assert_eq!(mg.funnel_edges[0].child, 3);
    assert_eq!(mg.funnel_edges[1].child, 4);
    assert!(
        mg.funnel_edges[1].parents.contains(&3),
        "y1 must depend on y0"
    );
    assert!(mg.funnel_edges[1].loc_expr.is_some());

    let v = [0.3, -0.4, 0.65, 1.2, -0.9];
    let mut u = vec![0.0; 5];
    let mut v_back = vec![0.0; 5];
    let mut scratch = TapeScratch::default();
    let ld = apply_funnel_forward(&mg.funnel_edges, &v, &mut u, &mut scratch);
    let ld_inv = apply_funnel_inverse(&mg.funnel_edges, &u, &mut v_back, &mut scratch);
    assert!((ld - ld_inv).abs() < 1e-13);
    for (a, b) in v.iter().zip(&v_back) {
        assert!((a - b).abs() < 1e-12);
    }

    // Exact cancellation: pullback gives pure std_normal on y0, y1!
    let total_lp = mg.graph.eval_log_density(&u).unwrap() + ld;
    let std_lp: f64 = -0.5 * (v[3] * v[3] + v[4] * v[4])
        + (0..3)
            .map(|i| -0.5 * v[i] * v[i] - 0.5 * (2.0 * core::f64::consts::PI).ln())
            .sum::<f64>();
    assert!((total_lp - std_lp).abs() < 1e-12, "{total_lp} vs {std_lp}");

    // VJP vs central finite differences (< 1e-8).
    let mut grad_u = vec![0.0; 5];
    let _ = mg.graph.eval_log_density_grad(&u, &mut grad_u).unwrap();
    let mut grad_v = vec![0.0; 5];
    let mut adj_u = vec![0.0; 5];
    apply_funnel_vjp(
        &mg.funnel_edges,
        &u,
        &grad_u,
        &mut grad_v,
        &mut adj_u,
        &mut scratch,
    );
    let fd = finite_diff_grad(
        |vv| {
            let mut uu = vec![0.0; 5];
            let mut sc = TapeScratch::default();
            let l = apply_funnel_forward(&mg.funnel_edges, vv, &mut uu, &mut sc);
            mg.graph.eval_log_density(&uu).unwrap() + l
        },
        &v,
        1e-6,
    );
    for i in 0..5 {
        assert!(
            (grad_v[i] - fd[i]).abs() < 1e-8,
            "dyadic VJP mismatch at {i}: {} vs {}",
            grad_v[i],
            fd[i]
        );
    }
}

#[test]
fn meas_error_missing_extracts_priors_not_likelihood_and_certifies_schur() {
    let mut g = FactorGraph::new();
    let mu_a = g
        .add_block("mu_a", VarType::Continuous, &[], false)
        .unwrap();
    let log_sa = g
        .add_block("log_sa", VarType::Continuous, &[], false)
        .unwrap();
    let mu_x = g
        .add_block("mu_x", VarType::Continuous, &[], false)
        .unwrap();
    let log_sx = g
        .add_block("log_sx", VarType::Continuous, &[], false)
        .unwrap();
    let bx = g.add_block("bx", VarType::Continuous, &[], false).unwrap();
    let bz = g.add_block("bz", VarType::Continuous, &[], false).unwrap();
    let log_sy = g
        .add_block("log_sy", VarType::Continuous, &[], false)
        .unwrap();
    let alpha = g
        .add_block("alpha", VarType::Continuous, &[3], true)
        .unwrap();
    let x_true = g
        .add_block("x_true", VarType::Continuous, &[6], true)
        .unwrap();

    let sa = g.var(log_sa, 0).exp();
    let sx = g.var(log_sx, 0).exp();
    let sy = g.var(log_sy, 0).exp();

    for j in 0..3 {
        g.add_factor(
            format!("alpha_p[{j}]"),
            FactorKind::Normal,
            &[g.var(alpha, j), g.var(mu_a, 0), sa.clone()],
        )
        .unwrap();
    }
    let y_data = [1.2, -0.5, 2.1, 0.4, -1.3, 0.8];
    let z_cov = [0.2, -0.4, 1.1, 0.0, 0.7, -0.9];
    let x_obs = [0.5, -0.2, 1.0, 0.1, -0.8, 0.3];
    let grp = [0, 0, 1, 1, 2, 2];

    let mut lik_expr = Expr::c(0.0);
    for i in 0..6 {
        g.add_factor(
            format!("x_prior[{i}]"),
            FactorKind::Normal,
            &[g.var(x_true, i), g.var(mu_x, 0), sx.clone()],
        )
        .unwrap();
        g.add_factor(
            format!("x_meas[{i}]"),
            FactorKind::Normal,
            &[Expr::c(x_obs[i]), g.var(x_true, i), Expr::c(0.3)],
        )
        .unwrap();
        let eta = g.var(alpha, grp[i])
            + g.var(bx, 0) * g.var(x_true, i)
            + g.var(bz, 0) * Expr::c(z_cov[i]);
        let resid = Expr::c(y_data[i]) - eta;
        lik_expr = lik_expr + Expr::c(-0.5) * (resid / sy.clone()).square() - g.var(log_sy, 0);
    }
    g.add_factor("y_lik", FactorKind::Expression, &[lik_expr])
        .unwrap();

    let mg = ModelGraph::from_factor_graph("manual", g);

    // Expect funnel edges for alpha (7..10) and x_true (10..16), NOT bx/bz/mu_a/mu_x.
    let children: Vec<usize> = mg.funnel_edges.iter().map(|e| e.child).collect();
    assert_eq!(children, (7..16).collect::<Vec<_>>());

    // CertifiedSchurBlock MUST pick x_true (size 6) with diagonal S_WW and 1 CPR color.
    let schur = mg
        .schur_blocks
        .iter()
        .find(|b| b.elim_coords == (10..16).collect::<Vec<_>>())
        .expect("expected CertifiedSchurBlock on x_true");
    assert!(schur.is_diagonal);
    assert_eq!(schur.n_colors, 1);
    assert_eq!(schur.cpr_colors, vec![0; 6]);
    // Precision depends on log_sx (3), bx (4), log_sy (6).
    assert!(schur.prec_parent_core_indices.contains(&3));
    assert!(schur.prec_parent_core_indices.contains(&4));
    assert!(schur.prec_parent_core_indices.contains(&6));
}

#[test]
fn eight_schools_certifies_diagonal_schur_and_opaque_leaf_blocks_it() {
    let mut g = FactorGraph::new();
    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let log_tau = g
        .add_block("log_tau", VarType::Continuous, &[], false)
        .unwrap();
    let theta = g
        .add_block("theta", VarType::Continuous, &[8], true)
        .unwrap();
    let tau = g.var(log_tau, 0).exp();
    let y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    let sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
    g.add_factor(
        "mu_p",
        FactorKind::Normal,
        &[g.var(mu, 0), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    g.add_factor(
        "lt_p",
        FactorKind::Normal,
        &[g.var(log_tau, 0), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    for j in 0..8 {
        g.add_factor(
            format!("th[{j}]"),
            FactorKind::Normal,
            &[g.var(theta, j), g.var(mu, 0), tau.clone()],
        )
        .unwrap();
        g.add_factor(
            format!("y[{j}]"),
            FactorKind::Normal,
            &[Expr::c(y[j]), g.var(theta, j), Expr::c(sigma[j])],
        )
        .unwrap();
    }

    let mg = ModelGraph::from_factor_graph("manual", g.clone());
    assert_eq!(mg.schur_blocks.len(), 1);
    assert_eq!(mg.schur_blocks[0].elim_coords, (2..10).collect::<Vec<_>>());
    assert!(mg.schur_blocks[0].is_diagonal);
    assert_eq!(mg.schur_blocks[0].n_colors, 1);

    // Negative test (Astra §2.1): touching W with an OpaqueLeaf MUST forbid admission.
    g.add_factor(
        "opaque_touch",
        FactorKind::OpaqueLeaf(OpaqueLeafSpec {
            name: "black_box".into(),
            handle: None,
        }),
        &[g.var(theta, 0)],
    )
    .unwrap();
    let mg_blocked = ModelGraph::from_factor_graph("manual", g);
    assert_eq!(mg_blocked.lift_level, LiftLevel::L1);
    assert!(
        mg_blocked.schur_blocks.is_empty(),
        "Astra §2.1: OpaqueLeaf touching W must prevent Schur certification"
    );
}

#[test]
fn stanlib_additions_log_sum_exp_flag_and_user_fn_opaque_fallback() {
    let mir = r"
    ((functions_block
      (((fdrt (ReturnType (UReal)))
        (fdname smooth_combo)
        (fdsuffix Fun_kind_none)
        (fdargs ((AutoDiffable x (UReal)) (AutoDiffable y (UReal))))
        (fdbody
         (Some
          (Block
           ((Decl (decl_adtype AutoDiffable) (decl_id m) (decl_type (Sized (SMatrix AoS (Lit Int 2) (Lit Int 2))))
             (initialize (Assign (FunApp (StanLib rep_matrix)
               ((FunApp (StanLib to_row_vector) ((FunApp (StanLib rep_vector) ((Lit Real 1.0) (Lit Int 2))))) (Lit Int 2))))))
            (Decl (decl_adtype AutoDiffable) (decl_id m2) (decl_type (Sized (SMatrix AoS (Lit Int 2) (Lit Int 2))))
             (initialize (Assign (FunApp (StanLib to_matrix) ((FunApp (StanLib to_vector) ((Var m))) (Lit Int 2) (Lit Int 2))))))
            (Decl (decl_adtype AutoDiffable) (decl_id t) (decl_type (Sized SReal))
             (initialize (Assign
              (FunApp (StanLib Plus__)
               ((FunApp (StanLib bernoulli_logit_lpmf) ((Lit Int 1) (Var x)))
                (FunApp (StanLib Plus__)
                 ((FunApp (StanLib poisson_log_lpmf) ((Lit Int 2) (Var y)))
                  (FunApp (StanLib Plus__)
                   ((FunApp (StanLib fmin) ((Var x) (Var y)))
                    (FunApp (StanLib Plus__)
                     ((FunApp (StanLib fmax) ((Var x) (Var y)))
                      (FunApp (StanLib Plus__)
                       ((FunApp (StanLib tanh) ((Var x)))
                        (FunApp (StanLib Plus__)
                         ((FunApp (StanLib cosh) ((Var y)))
                          (FunApp (StanLib Plus__)
                           ((FunApp (StanLib abs) ((Var x)))
                            (FunApp (StanLib Plus__)
                             ((FunApp (StanLib pi) ())
                              (FunApp (StanLib Plus__)
                               ((FunApp (StanLib log2) ())
                                (FunApp (StanLib log1m_exp) ((Lit Real -0.5))))))))))))))))))))))))
            (Return (Some (FunApp (StanLib Plus__) ((Var t) (FunApp (StanLib sum) ((Var m2)))))))))))
        (fdloc <opaque>))))
     (input_vars ())
     (prepare_data ())
     (log_prob
      ((Decl (decl_adtype AutoDiffable) (decl_id x) (decl_type (Sized SReal)) (initialize Unassigned))
       (Decl (decl_adtype AutoDiffable) (decl_id y) (decl_type (Sized SReal)) (initialize Unassigned))
       (TargetPE (FunApp (UserDefined smooth_combo Fun_kind_none) ((Var x) (Var y))))
       (TargetPE (FunApp (StanLib log_sum_exp) ((Var x) (Var y))))))
     (output_vars
      ((x <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity)))
       (y <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity))))))
    ";
    let mg = ModelGraph::from_stan_mir(mir, None, "{}").unwrap();
    assert_eq!(mg.lift_level, LiftLevel::L2);
    assert!(mg.has_log_sum_exp);
    let x = -0.7_f64;
    let y = 0.4_f64;
    let lp = mg.graph.eval_log_density(&[x, y]).unwrap();
    let want = (1.0 * x - (1.0 + x.exp()).ln())
        + (2.0 * y - y.exp() - 2.0_f64.ln())
        + x.min(y)
        + x.max(y)
        + x.tanh()
        + y.cosh()
        + x.abs()
        + core::f64::consts::PI
        + core::f64::consts::LN_2
        + (1.0 - (-0.5_f64).exp()).ln()
        + 4.0
        + (x.exp() + y.exp()).ln();
    assert!((lp - want).abs() < 1e-12, "{lp} vs {want}");

    // Unsupported user-defined function falls back to L1 OpaqueLeaf over exact slot deps.
    let mir_opaque = r"
    ((functions_block
      (((fdrt (ReturnType (UReal)))
        (fdname pk_solve_trbdf2)
        (fdsuffix Fun_kind_none)
        (fdargs ((AutoDiffable k (UReal))))
        (fdbody (Some (Block ((Return (Some (FunApp (StanLib unknown_ode_op) ((Var k)))))))))
        (fdloc <opaque>))))
     (input_vars ())
     (prepare_data ())
     (log_prob
      ((Decl (decl_adtype AutoDiffable) (decl_id k) (decl_type (Sized SReal)) (initialize Unassigned))
       (Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized SReal)) (initialize Unassigned))
       (TargetPE (FunApp (UserDefined pk_solve_trbdf2 Fun_kind_none) ((Var k))))
       (TargetPE (FunApp (StanLib std_normal_lpdf) ((Var z))))))
     (output_vars
      ((k <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity)))
       (z <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity))))))
    ";
    let mg_op = ModelGraph::from_stan_mir(mir_opaque, None, "{}").unwrap();
    assert_eq!(mg_op.lift_level, LiftLevel::L1);
    let opaque_f = mg_op
        .graph
        .factors()
        .iter()
        .find(|f| matches!(f.kind, FactorKind::OpaqueLeaf(_)))
        .expect("expected OpaqueLeaf");
    assert_eq!(opaque_f.scope, vec![0], "exact dependency on k only");
}

#[test]
fn hmm_dot_self_left_associated_product_extracts_funnels() {
    // Regression test for `(-0.5 * dot_self(tr - pop_tr)) * exp(-2 * log_tau)` where
    // `neg_two_w` is `(-2.0) * (exp(-2*log_tau) * (-0.5))` (product of two negative factors).
    let mut g = FactorGraph::new();
    let pop = g
        .add_block("pop_tr", VarType::Continuous, &[2], false)
        .unwrap();
    let ltau = g
        .add_block("log_tau", VarType::Continuous, &[], false)
        .unwrap();
    let tr = g.add_block("tr", VarType::Continuous, &[4], false).unwrap();

    // Nonzero-mean prior on pop_tr, shared across 2 groups of 2 transitions.
    let inv_t2 = (Expr::c(-2.0) * g.var(ltau, 0)).exp();
    let sum1 = (g.var(tr, 0) - g.var(pop, 0)).square() + (g.var(tr, 1) - g.var(pop, 1)).square();
    let sum2 = (g.var(tr, 2) - g.var(pop, 0)).square() + (g.var(tr, 3) - g.var(pop, 1)).square();
    let lp1 = (Expr::c(-0.5) * sum1) * inv_t2.clone() - Expr::c(2.0) * g.var(ltau, 0);
    let lp2 = (Expr::c(-0.5) * sum2) * inv_t2 - Expr::c(2.0) * g.var(ltau, 0);
    g.add_factor("grp1", FactorKind::Expression, &[lp1])
        .unwrap();
    g.add_factor("grp2", FactorKind::Expression, &[lp2])
        .unwrap();

    let mg = ModelGraph::from_factor_graph("manual", g);
    assert_eq!(
        mg.funnel_edges.len(),
        4,
        "all 4 hierarchical tr coords must extract funnel edges: {:?}",
        mg.funnel_edges
    );
    for (k, edge) in mg.funnel_edges.iter().enumerate() {
        assert_eq!(edge.child, 3 + k);
        assert!(edge.loc_expr.is_some());
        assert!(edge.parents.contains(&2), "must depend on log_tau");
    }
}

#[test]
fn adversarial_user_fn_local_does_not_shadow_model_parameter() {
    // Helium #1 P0-1: A local variable `mu` inside a user-defined function MUST NOT
    // alias the top-level model parameter `mu`.
    let mir = r"
    ((functions_block
      (((fdrt (ReturnType (UReal)))
        (fdname shadow_fn)
        (fdsuffix Fun_kind_none)
        (fdargs ((AutoDiffable x (UReal))))
        (fdbody
         (Some
          (Block
           ((Decl (decl_adtype AutoDiffable) (decl_id mu) (decl_type (Sized SReal))
             (initialize (Assign (Lit Real 5.0))))
            (Return (Some (FunApp (StanLib Plus__) ((Var x) (Var mu)))))))))
        (fdloc <opaque>))))
     (input_vars ())
     (prepare_data ())
     (log_prob
      ((Decl (decl_adtype AutoDiffable) (decl_id mu) (decl_type (Sized SReal)) (initialize Unassigned))
       (TargetPE (FunApp (UserDefined shadow_fn Fun_kind_none) ((Var mu))))))
     (output_vars
      ((mu <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity))))))
    ";
    let mg = ModelGraph::from_stan_mir(mir, None, "{}").unwrap();
    let lp = mg.graph.eval_log_density(&[2.0]).unwrap();
    // Correct: 2.0 + 5.0 = 7.0 (if shadowed, it would evaluate to 2.0 + 2.0 = 4.0).
    assert!((lp - 7.0).abs() < 1e-12, "lp={lp} expected 7.0");
}

#[test]
fn adversarial_reject_and_fatal_error_fall_back_to_l0() {
    // Helium #1 P1-1: `reject()` and `fatal_error()` must NOT silently become `Ok(())`.
    for stmt in ["reject", "fatal_error"] {
        let mir = format!(
            r#"
            ((functions_block ())
             (input_vars ())
             (prepare_data ())
             (log_prob
              ((Decl (decl_adtype AutoDiffable) (decl_id x) (decl_type (Sized SReal)) (initialize Unassigned))
               (NRFunApp (StanLib {stmt}) ((Lit Str "bad")))
               (TargetPE (FunApp (StanLib std_normal_lpdf) ((Var x))))))
             (output_vars
              ((x <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity))))))
            "#
        );
        let mg = ModelGraph::from_stan_mir(&mir, None, "{}").unwrap();
        assert_eq!(
            mg.lift_level,
            numenomics_ir::LiftLevel::L0,
            "{stmt} must fall back to L0, got {:?}",
            mg.lift_level
        );
    }
}

#[test]
fn adversarial_log_mix_zero_weight_has_no_nan() {
    // Astra P1.11: exact zero mixing weight (`-inf` endpoint) must return exact finite lp2.
    let mir = r"
    ((functions_block ())
     (input_vars ())
     (prepare_data ())
     (log_prob
      ((Decl (decl_adtype AutoDiffable) (decl_id x) (decl_type (Sized SReal)) (initialize Unassigned))
       (TargetPE (FunApp (StanLib log_mix)
         ((Lit Real 0.0)
          (FunApp (StanLib normal_lpdf) ((Var x) (Lit Real 10.0) (Lit Real 1.0)))
          (FunApp (StanLib std_normal_lpdf) ((Var x))))))))
     (output_vars
      ((x <opaque> ((out_unconstrained_st SReal) (out_constrained_st SReal) (out_block Parameters) (out_trans Identity))))))
    ";
    let mg = ModelGraph::from_stan_mir(mir, None, "{}").unwrap();
    let x = 0.5_f64;
    let lp = mg.graph.eval_log_density(&[x]).unwrap();
    let expected = -0.5 * x * x - 0.5 * (2.0 * core::f64::consts::PI).ln();
    assert!(lp.is_finite(), "log_mix(0.0, ..) produced non-finite {lp}");
    assert!((lp - expected).abs() < 1e-12, "lp={lp} expected {expected}");
    let mut grad = [0.0_f64; 1];
    let _ = mg.graph.eval_log_density_grad(&[x], &mut grad).unwrap();
    assert!(grad[0].is_finite());
    assert!((grad[0] - (-x)).abs() < 1e-12);
}

#[test]
fn adversarial_simplify_ln_preserves_negative_branch_of_product_scale() {
    // Helium #1 P0-2 & Astra P0.4: `Normal(0, (u+1)*(u+1))` must preserve support at `u = -2`.
    let mut g = FactorGraph::new();
    let blk = g.add_block("p", VarType::Continuous, &[2], false).unwrap();
    let u = g.var(blk, 0);
    let y = g.var(blk, 1);
    let scale = (u.clone() + Expr::c(1.0)) * (u.clone() + Expr::c(1.0));
    g.add_factor("prior_u", FactorKind::StdNormal, core::slice::from_ref(&u))
        .unwrap();
    g.add_factor("child_y", FactorKind::Normal, &[y, Expr::c(0.0), scale])
        .unwrap();

    let mg = ModelGraph::from_factor_graph("manual", g);
    assert_eq!(mg.funnel_edges.len(), 1);
    let mut scratch = TapeScratch::default();
    let mut u_out = [0.0_f64; 2];
    let log_det = mg.funnel_forward(&[-2.0, 0.7], &mut u_out, &mut scratch);
    assert!(
        log_det.is_finite(),
        "log_det at u=-2 must be finite, got {log_det}"
    );
    assert!(
        log_det.abs() < 1e-12,
        "scale=(-1)^2=1 -> log_det=0, got {log_det}"
    );
    assert!((u_out[1] - 0.7).abs() < 1e-12);
}

#[test]
fn adversarial_std_normal_scaled_records_precision_parent_core_indices() {
    // Astra P0.1: `StdNormal(exp(u) * w_i)` must record `u` (core index 0) as a precision parent.
    let mut g = FactorGraph::new();
    let u_blk = g.add_block("u", VarType::Continuous, &[], false).unwrap();
    let w_blk = g.add_block("w", VarType::Continuous, &[4], false).unwrap();
    let u = g.var(u_blk, 0);
    g.add_factor("prior_u", FactorKind::StdNormal, core::slice::from_ref(&u))
        .unwrap();
    for i in 0..4 {
        let term = u.clone().exp() * g.var(w_blk, i);
        g.add_factor(format!("w_{i}"), FactorKind::StdNormal, &[term])
            .unwrap();
    }
    let mg = ModelGraph::from_factor_graph("manual", g);
    assert_eq!(mg.schur_blocks.len(), 1);
    let blk = &mg.schur_blocks[0];
    assert_eq!(blk.core_coords, vec![0]);
    assert_eq!(blk.prec_parent_core_indices, vec![0]);
    assert!(blk.diag_prec_exprs.is_some());
}

#[test]
fn adversarial_non_diagonal_schur_without_solo_diag_spd_is_rejected() {
    // Astra P1.10: A coupled rank-deficient quadratic factor over (w0, w1) has positive
    // diagonal entries in isolation but is NOT SPD and must NOT be admitted.
    let mut g = FactorGraph::new();
    let u_blk = g.add_block("u", VarType::Continuous, &[], false).unwrap();
    let w_blk = g.add_block("w", VarType::Continuous, &[2], false).unwrap();
    g.add_factor("prior_u", FactorKind::StdNormal, &[g.var(u_blk, 0)])
        .unwrap();
    // Only `(w0 + w1)^2` — diagonals are both `+1`, off-diag is `+1`, eigenvalues are `{0, 2}` (singular!).
    g.add_factor(
        "coupled",
        FactorKind::StdNormal,
        &[g.var(w_blk, 0) + g.var(w_blk, 1)],
    )
    .unwrap();
    let mg = ModelGraph::from_factor_graph("manual", g);
    assert!(
        mg.schur_blocks.is_empty(),
        "singular non-diagonal block must NOT be certified SPD: {:?}",
        mg.schur_blocks
    );
}

#[test]
fn few_group_extracts_both_arrowhead_and_one_color_subblock_without_shadowing() {
    // Packed 6D single-block model mirroring `few_group`:
    // u[0]=mu, u[1]=log_tau, u[2..6]=theta[1..4].
    let mut g = FactorGraph::new();
    let u = g.add_block("u", VarType::Continuous, &[6], false).unwrap();
    let mu = g.var(u, 0);
    let log_tau = g.var(u, 1);
    let inv_tau2 = (Expr::c(-2.0) * log_tau.clone()).exp();
    g.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[mu.clone(), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    g.add_factor(
        "lt_prior",
        FactorKind::Normal,
        &[log_tau.clone().exp(), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    let y_bar = [1.2, -0.5, 0.8, 2.1];
    let n_j = [4.0, 6.0, 5.0, 3.0];
    let mut expr = log_tau.clone() - Expr::c(4.0) * log_tau;
    for j in 0..4 {
        let th = g.var(u, 2 + j);
        expr = expr
            + Expr::c(-0.5) * (th.clone() - mu.clone()).square() * inv_tau2.clone()
            + Expr::c(-0.5 * n_j[j]) * (th - Expr::c(y_bar[j])).square();
    }
    g.add_factor("hier_lik", FactorKind::Expression, &[expr])
        .unwrap();

    let mg = ModelGraph::from_factor_graph("manual", g.clone());
    let arrow = mg
        .schur_blocks
        .iter()
        .find(|b| b.elim_coords == vec![0, 2, 3, 4, 5])
        .expect("expected 5D arrowhead block [mu, theta[1..4]]");
    assert!(!arrow.is_diagonal);
    assert_eq!(arrow.core_coords, vec![1]);
    assert!(arrow.sparse_prec_exprs.is_some());
    assert_eq!(arrow.prec_parent_core_indices, vec![0]);

    let sub = mg
        .schur_blocks
        .iter()
        .find(|b| b.elim_coords == vec![2, 3, 4, 5])
        .expect("1-color diagonal sub-block theta[1..4] must NOT be shadowed by arrowhead");
    assert!(sub.is_diagonal);
    assert_eq!(sub.n_colors, 1);
    assert_eq!(sub.core_coords, vec![0, 1]);
    assert!(sub.diag_prec_exprs.is_some());

    // Adversarial: coupling a non-quadratic term on `mu` (`exp(mu)` in prior) MUST exclude
    // `mu` from all Schur blocks while still retaining the 1-color `theta[1..4]` block.
    g.add_factor(
        "nonquad_mu",
        FactorKind::Expression,
        &[Expr::c(-0.1) * mu.exp()],
    )
    .unwrap();
    let mg_nonquad = ModelGraph::from_factor_graph("manual", g);
    assert!(
        mg_nonquad
            .schur_blocks
            .iter()
            .all(|b| !b.elim_coords.contains(&0)),
        "non-quadratic hub mu must NOT be admitted into any Schur block: {:?}",
        mg_nonquad.schur_blocks
    );
    assert!(
        mg_nonquad
            .schur_blocks
            .iter()
            .any(|b| b.elim_coords == vec![2, 3, 4, 5] && b.is_diagonal && b.n_colors == 1),
        "1-color theta sub-block must remain certified when hub mu is non-quadratic"
    );
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn woodbury_extracts_dot_self_expression_with_gaussian_and_non_gaussian_intercept() {
    let (n, p) = (6_usize, 10_usize);
    let build_model = |cauchy_alpha: bool, div_sigma_form: bool, flip_sign: bool| {
        let mut g = FactorGraph::new();
        let alpha_b = g
            .add_block("alpha", VarType::Continuous, &[], false)
            .unwrap();
        let lsig_b = g
            .add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        let ls_b = g
            .add_block("log_s", VarType::Continuous, &[p], false)
            .unwrap();
        let beta_b = g
            .add_block("beta", VarType::Continuous, &[p], false)
            .unwrap();

        let alpha = g.var(alpha_b, 0);
        let lsig = g.var(lsig_b, 0);
        if cauchy_alpha {
            // Non-Gaussian Cauchy prior on alpha: must remain in core_coords.
            let cauchy = -(Expr::c(1.0) + (alpha.clone() * Expr::c(0.5)).square()).ln();
            g.add_factor("alpha_cauchy", FactorKind::Expression, &[cauchy])
                .unwrap();
        } else {
            let norm_alpha = Expr::c(-0.5) * (alpha.clone() / Expr::c(2.0)).square();
            g.add_factor("alpha_normal", FactorKind::Expression, &[norm_alpha])
                .unwrap();
        }
        g.add_factor(
            "lsig_prior",
            FactorKind::StdNormal,
            std::slice::from_ref(&lsig),
        )
        .unwrap();
        for j in 0..p {
            g.add_factor("ls_prior", FactorKind::StdNormal, &[g.var(ls_b, j)])
                .unwrap();
        }

        // Hand-written diagonal Gaussian prior: -0.5 * dot_self(beta ./ exp(log_s)) - sum(log_s)
        let mut prior_sq = Expr::c(0.0);
        let mut sum_ls = Expr::c(0.0);
        for j in 0..p {
            let ls_j = g.var(ls_b, j);
            prior_sq = prior_sq + (g.var(beta_b, j) / ls_j.clone().exp()).square();
            sum_ls = sum_ls + ls_j;
        }
        let prior_expr = Expr::c(-0.5) * prior_sq - sum_ls;
        g.add_factor("beta_prior", FactorKind::Expression, &[prior_expr])
            .unwrap();

        // Hand-written linear-Gaussian likelihood in dot_self form.
        let mut lik_sq = Expr::c(0.0);
        for i in 0..n {
            let yi = 0.3 * (i as f64) - 0.5;
            let mut lin = alpha.clone();
            for j in 0..p {
                let xij = (((i * 7 + j * 11) as f64) * 0.29).sin();
                lin = lin + Expr::c(xij) * g.var(beta_b, j);
            }
            let resid = if flip_sign {
                lin - Expr::c(yi)
            } else {
                Expr::c(yi) - lin
            };
            let term = if div_sigma_form {
                (resid / lsig.clone().exp()).square()
            } else {
                resid.square()
            };
            lik_sq = lik_sq + term;
        }
        let lik_expr = if div_sigma_form {
            Expr::c(-0.5) * lik_sq - Expr::c(n as f64) * lsig
        } else {
            Expr::c(-0.5) * lik_sq * (Expr::c(-2.0) * lsig.clone()).exp() - Expr::c(n as f64) * lsig
        };
        g.add_factor("lik", FactorKind::Expression, &[lik_expr])
            .unwrap();
        ModelGraph::from_factor_graph("manual", g)
    };

    // Case 1: Gaussian alpha -> eliminates alpha + 10 betas (p_dim = 11, core_dim = 11).
    let mg_gauss = build_model(false, false, false);
    assert_eq!(mg_gauss.woodbury_blocks.len(), 1);
    let wb = &mg_gauss.woodbury_blocks[0];
    assert_eq!((wb.n_obs, wb.p_dim), (n, p + 1));
    assert_eq!(wb.core_coords.len(), 1 + p);
    assert_eq!(wb.obs_var_exprs.len(), 1);
    let mut sc = TapeScratch::default();
    let u_core: Vec<f64> = (0..wb.core_coords.len())
        .map(|k| -0.3 + 0.07 * (k as f64))
        .collect();
    let got_s2 = wb.obs_var_exprs[0].eval_val(&u_core, &mut sc);
    assert!((got_s2 - (2.0 * u_core[0]).exp()).abs() < 1e-12);
    assert!((wb.prior_var_exprs[0].eval_val(&u_core, &mut sc) - 4.0).abs() < 1e-12);
    for j in 0..p {
        let got_d = wb.prior_var_exprs[1 + j].eval_val(&u_core, &mut sc);
        assert!((got_d - (2.0 * u_core[1 + j]).exp()).abs() < 1e-12);
    }

    // Case 2: Cauchy alpha -> alpha stays in core_coords, only 10 betas eliminated.
    let mg_cauchy = build_model(true, false, false);
    assert_eq!(mg_cauchy.woodbury_blocks.len(), 1);
    assert_eq!(
        (
            mg_cauchy.woodbury_blocks[0].n_obs,
            mg_cauchy.woodbury_blocks[0].p_dim
        ),
        (n, p)
    );
    assert!(mg_cauchy.woodbury_blocks[0].core_coords.contains(&0));

    // Case 3: `/ exp(log_sigma)` and flipped `X * beta - y` residual form.
    let mg_div = build_model(false, true, true);
    assert_eq!(mg_div.woodbury_blocks.len(), 1);
    assert_eq!(
        (
            mg_div.woodbury_blocks[0].n_obs,
            mg_div.woodbury_blocks[0].p_dim
        ),
        (n, p + 1)
    );
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::items_after_statements,
    clippy::too_many_lines
)]
fn woodbury_rejects_non_gaussian_and_adversarial_expressions() {
    let (n, p) = (4_usize, 8_usize);
    enum Poison {
        StudentT,
        Cubic,
        Sin,
        QuarticSq,
        CrossPrior,
        PositiveSq,
    }
    for poison in [
        Poison::StudentT,
        Poison::Cubic,
        Poison::Sin,
        Poison::QuarticSq,
        Poison::CrossPrior,
        Poison::PositiveSq,
    ] {
        let mut g = FactorGraph::new();
        let lsig_b = g
            .add_block("log_sigma", VarType::Continuous, &[], false)
            .unwrap();
        let beta_b = g
            .add_block("beta", VarType::Continuous, &[p], false)
            .unwrap();
        let lsig = g.var(lsig_b, 0);
        g.add_factor("lsig_p", FactorKind::StdNormal, std::slice::from_ref(&lsig))
            .unwrap();

        let mut prior_sq = Expr::c(0.0);
        for j in 0..p {
            prior_sq = prior_sq + g.var(beta_b, j).square();
        }
        let mut prior_expr = Expr::c(-0.5) * prior_sq;
        match poison {
            Poison::Cubic => {
                for j in 0..p {
                    let bj = g.var(beta_b, j);
                    prior_expr = prior_expr + Expr::c(0.01) * bj.clone() * bj.clone() * bj;
                }
            }
            Poison::Sin => {
                for j in 0..p {
                    let bj = g.var(beta_b, j);
                    prior_expr = prior_expr + (bj.clone().exp() / (Expr::c(1.0) + bj.exp()));
                }
            }
            Poison::QuarticSq => {
                for j in 0..p {
                    prior_expr = prior_expr + Expr::c(-0.5) * g.var(beta_b, j).square().square();
                }
            }
            Poison::CrossPrior => {
                for j in (0..p).step_by(2) {
                    prior_expr = prior_expr
                        + Expr::c(-0.5) * (g.var(beta_b, j) - g.var(beta_b, j + 1)).square();
                }
            }
            Poison::PositiveSq => {
                for j in 0..p {
                    prior_expr = prior_expr + Expr::c(0.5) * g.var(beta_b, j).square();
                }
            }
            Poison::StudentT => {}
        }
        g.add_factor("prior", FactorKind::Expression, &[prior_expr])
            .unwrap();

        let mut lik_sq = Expr::c(0.0);
        for i in 0..n {
            let mut lin = Expr::c(0.0);
            for j in 0..p {
                lin = lin + Expr::c((((i * 5 + j * 3) as f64) * 0.4).cos()) * g.var(beta_b, j);
            }
            lik_sq = lik_sq + (Expr::c(0.5 * (i as f64)) - lin).square();
        }
        let lik_expr = match poison {
            Poison::StudentT => {
                Expr::c(-2.5)
                    * (Expr::c(1.0) + lik_sq * (Expr::c(-2.0) * lsig).exp() / Expr::c(4.0)).ln()
            }
            _ => Expr::c(-0.5) * lik_sq * (Expr::c(-2.0) * lsig).exp(),
        };
        g.add_factor("lik", FactorKind::Expression, &[lik_expr])
            .unwrap();

        let mg = ModelGraph::from_factor_graph("manual", g);
        assert!(
            mg.woodbury_blocks.is_empty(),
            "non-Gaussian/poisoned model must NOT extract a WoodburyLinearBlock"
        );
    }

    // Single-coordinate cubic perturbation on beta[0] MUST exclude beta[0] from elim_coords
    // (keeping beta[0] in core_coords rather than falsely collapsing a non-Gaussian coord).
    let mut g = FactorGraph::new();
    let lsig_b = g
        .add_block("log_sigma", VarType::Continuous, &[], false)
        .unwrap();
    let beta_b = g
        .add_block("beta", VarType::Continuous, &[p], false)
        .unwrap();
    let lsig = g.var(lsig_b, 0);
    g.add_factor("lsig_p", FactorKind::StdNormal, std::slice::from_ref(&lsig))
        .unwrap();
    let mut prior_sq = Expr::c(0.0);
    for j in 0..p {
        prior_sq = prior_sq + g.var(beta_b, j).square();
    }
    let b0 = g.var(beta_b, 0);
    let prior_expr = Expr::c(-0.5) * prior_sq + Expr::c(0.01) * b0.clone() * b0.clone() * b0;
    g.add_factor("prior", FactorKind::Expression, &[prior_expr])
        .unwrap();
    let mut lik_sq = Expr::c(0.0);
    for i in 0..n {
        let mut lin = Expr::c(0.0);
        for j in 0..p {
            lin = lin + Expr::c((((i * 5 + j * 3) as f64) * 0.4).cos()) * g.var(beta_b, j);
        }
        lik_sq = lik_sq + (Expr::c(0.5 * (i as f64)) - lin).square();
    }
    g.add_factor(
        "lik",
        FactorKind::Expression,
        &[Expr::c(-0.5) * lik_sq * (Expr::c(-2.0) * lsig).exp()],
    )
    .unwrap();
    let mg = ModelGraph::from_factor_graph("manual", g);
    for wb in &mg.woodbury_blocks {
        assert!(
            !wb.elim_coords.contains(&1),
            "non-Gaussian beta[0] (coord 1) MUST NEVER be eliminated: {:?}",
            wb.elim_coords
        );
    }
}

#[test]
fn lifted_factor_graph_audit_provenance_never_clones_unverified_density() {
    use numenomics_ir::graph::OpaqueLeafSpec;
    use numenomics_ir::{AffinePeel, CompiledDensity, DensityAuditProvenance};

    // 1. Clean compilable unpeeled graph -> DirectFromGraph.
    let mut clean = FactorGraph::new();
    let x = clean
        .add_block("x", VarType::Continuous, &[2], false)
        .unwrap();
    clean
        .add_factor("p0", FactorKind::StdNormal, &[clean.var(x, 0)])
        .unwrap();
    clean
        .add_factor(
            "p1",
            FactorKind::Normal,
            &[clean.var(x, 1), Expr::c(0.0), clean.var(x, 0).exp()],
        )
        .unwrap();
    let mg_clean = ModelGraph::from_lifted_factor_graph("num", clean.clone(), None, false, || None);
    assert_eq!(
        mg_clean.density_audit_provenance(false),
        DensityAuditProvenance::DirectFromGraph
    );
    assert!(mg_clean.compiled_density_from_graph(false));
    assert!(mg_clean.compile_density().is_ok());

    // 2. Graph with an opaque leaf cannot compile -> explicitly Unverified, compile_density Err.
    let mut opaque = clean.clone();
    opaque
        .add_factor(
            "opaque_lik",
            FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                name: "black-box ODE".into(),
                handle: None,
            }),
            &[opaque.var(x, 0), opaque.var(x, 1)],
        )
        .unwrap();
    let mg_opaque =
        ModelGraph::from_lifted_factor_graph("num", opaque.clone(), None, false, || None);
    assert_eq!(
        mg_opaque.density_audit_provenance(false),
        DensityAuditProvenance::Unverified
    );
    assert!(!mg_opaque.compiled_density_from_graph(false));
    assert!(mg_opaque.compile_density().is_err());

    // 3. Peeled graph that compiles directly -> DirectFromGraph(peeled=true), Unverified(peeled=false).
    let peel = AffinePeel::new(vec![2.0, 0.0, 0.0, 3.0], vec![0.5, -0.5], 2, "u").unwrap();
    let mg_peeled = ModelGraph::from_lifted_factor_graph(
        "num",
        clean.clone(),
        Some(peel.clone()),
        false,
        || None,
    );
    assert_eq!(
        mg_peeled.density_audit_provenance(true),
        DensityAuditProvenance::DirectFromGraph
    );
    assert!(mg_peeled.compiled_density_from_graph(true));
    assert!(
        mg_peeled
            .compile_peeled_density()
            .is_some_and(|r| r.is_ok())
    );
    assert_eq!(
        mg_peeled.density_audit_provenance(false),
        DensityAuditProvenance::Unverified
    );
    assert!(
        mg_peeled.compile_density().is_err(),
        "peeled graph must never compile u-space graph as z-space unpeeled density"
    );

    // 4. Peeled opaque graph with independent peeled_source_density -> IndependentSourceLift,
    //    and peel_only_clone() strips graph-derived structural certificates while retaining peel.
    let indep_peeled = CompiledDensity::compile(&clean).unwrap();
    let mg_peeled_opaque =
        ModelGraph::from_lifted_factor_graph("num", opaque, Some(peel), false, || {
            Some(indep_peeled)
        });
    assert_eq!(
        mg_peeled_opaque.density_audit_provenance(true),
        DensityAuditProvenance::IndependentSourceLift
    );
    assert!(!mg_peeled_opaque.compiled_density_from_graph(true));
    assert!(
        mg_peeled_opaque
            .compile_peeled_density()
            .is_some_and(|r| r.is_ok())
    );
    assert!(!mg_peeled_opaque.funnel_edges.is_empty());
    let stripped = mg_peeled_opaque.peel_only_clone();
    assert!(stripped.affine_peel.is_some());
    assert_eq!(stripped.funnel_edges.len(), 0);
    assert_eq!(stripped.schur_blocks.len(), 0);
    assert_eq!(stripped.woodbury_blocks.len(), 0);
    assert!(stripped.uncollapsed_gp.is_none());
}
