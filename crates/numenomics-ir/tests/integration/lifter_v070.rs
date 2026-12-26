//! Adversarial differential and soundness regression tests for Cascade 0.7.0 IR fixes:
//! 1. Intervening indexed mutation between two affine peels must block composition (P0-1).
//! 2. Non-identity parameter transform `<offset=mu>` must block the first peel (P0-1).
//! 3. Shadowing `Decl` inside a nested `Block` must not clobber outer bindings (P0-2).
//! 4. Overloaded Stan user functions must be treated conservatively as opaque (P0-3).
//! 5. `_lp` user function inside a budget-exhausted loop must emit an opaque remainder (P0-4).
//! 6. 30,000-iteration scalar accumulator on a 2 MiB thread stack must not overflow (P1).
//! 7. `AffinePeel::new` / `AffinePeel::after` reject bad shift lengths and non-finite entries.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use super::common;
use common::{assert_rel, ln_normal};
use numenomics_ir::graph::FactorKind;
use numenomics_ir::model_graph::ModelGraph;
use numenomics_ir::stan_mir::{AffinePeel, LiftLevel};

fn lift(mir: &str, data: &str) -> ModelGraph {
    ModelGraph::from_stan_mir(mir, None, data).unwrap()
}

fn is_opaque(k: &FactorKind) -> bool {
    matches!(k, FactorKind::OpaqueLeaf(_))
}

/// 1. Intervening indexed mutation `u[2] = 2 * u[2] - u[3]` between two peels must block
///    composition of the second peel.
#[test]
fn intervening_indexed_mutation_blocks_peel_composition() {
    let mir = r"
((functions_block ())
 (input_vars
  ((d <opaque> SInt)
   (A <opaque> (SMatrix AoS (Lit Int 4) (Lit Int 4)))
   (Q <opaque> (SMatrix AoS (Lit Int 4) (Lit Int 4)))
   (b <opaque> (SVector AoS (Lit Int 4)))
   (c <opaque> (SVector AoS (Lit Int 4)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id d) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Lit Int 4) (Lit Int 4)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id Q) (decl_type (Sized (SMatrix AoS (Lit Int 4) (Lit Int 4)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id b) (decl_type (Sized (SVector AoS (Lit Int 4)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id c) (decl_type (Sized (SVector AoS (Lit Int 4)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Lit Int 4)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id u)
    (decl_type (Sized (SVector AoS (Lit Int 4))))
    (initialize (Assign (FunApp (StanLib Plus__ FnPlain AoS) ((FunApp (StanLib Times__ FnPlain AoS) ((Var A) (Var z))) (Var b))))))
   (Assignment ((LVariable u) ((Single (Lit Int 2)))) UReal
    (FunApp (StanLib Minus__ FnPlain AoS)
     ((FunApp (StanLib Times__ FnPlain AoS) ((Lit Real 2.0) (Indexed (Var u) ((Single (Lit Int 2))))))
      (Indexed (Var u) ((Single (Lit Int 3)))))))
   (Decl (decl_adtype AutoDiffable) (decl_id w)
    (decl_type (Sized (SVector AoS (Lit Int 4))))
    (initialize (Assign (FunApp (StanLib Plus__ FnPlain AoS) ((FunApp (StanLib Times__ FnPlain AoS) ((Var Q) (Var u))) (Var c))))))
   (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf false) AoS) ((Var w) (Lit Real 0.0) (Lit Real 1.0))))))
 (output_vars
  ((z <opaque> ((out_constrained_st (SVector AoS (Lit Int 4))) (out_unconstrained_st (SVector AoS (Lit Int 4))) (out_block Parameters) (out_trans Identity))))))
";
    let a = [
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 1.5, 0.0, 0.0],
        [0.0, 0.0, 1.2, 0.0],
        [0.0, 0.0, 0.0, 0.9],
    ];
    let q = [
        [1.0, 0.5, 0.0, 0.0],
        [0.0, 1.0, -0.5, 0.0],
        [0.0, 0.0, 1.0, 0.25],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let b = [0.1, -0.2, 0.3, -0.4];
    let c = [0.0, 0.2, -0.1, 0.5];
    let data = format!(r#"{{"d": 4, "A": {a:?}, "Q": {q:?}, "b": {b:?}, "c": {c:?}}}"#);
    let mg = lift(mir, &data);
    assert_eq!(mg.lift_level, LiftLevel::L2);
    let peel = mg.affine_peel.as_ref().expect("first peel should succeed");
    assert_eq!(
        peel.peeled_var, "u",
        "second peel must NOT compose across intervening mutation u[2] = 2*u[2] - u[3]"
    );
    // Verify exact log-density in `u` coordinates includes the mutated `u[2] = 2*u[2] - u[3]`.
    let u = [0.3, -0.7, 0.5, 0.2];
    let u_mut = [u[0], 2.0 * u[1] - u[2], u[2], u[3]];
    let w: [f64; 4] =
        std::array::from_fn(|i| c[i] + (0..4).map(|k| q[i][k] * u_mut[k]).sum::<f64>());
    let want: f64 = w.iter().map(|&wi| ln_normal(wi, 0.0, 1.0)).sum();
    let got = mg.graph.eval_log_density(&u).unwrap();
    assert_rel(got, want, 1e-12, "mutated u lp");
}

/// 2. `<offset=mu>` parameter transform on `z` must prevent peeling so the offset is never dropped.
#[test]
fn offset_parameter_transform_blocks_peel() {
    let mir = r"
((functions_block ())
 (input_vars
  ((mu <opaque> SReal)
   (A <opaque> (SMatrix AoS (Lit Int 2) (Lit Int 2)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id mu) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Lit Int 2) (Lit Int 2)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Lit Int 2)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id u)
    (decl_type (Sized (SVector AoS (Lit Int 2))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Var A) (Var z))))))
   (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf false) AoS) ((Var u) (Lit Real 0.0) (Lit Real 1.0))))))
 (output_vars
  ((z <opaque> ((out_constrained_st (SVector AoS (Lit Int 2)))
                (out_unconstrained_st (SVector AoS (Lit Int 2)))
                (out_block Parameters)
                (out_trans (OffsetMultiplier (Var mu) (Lit Real 1.0))))))))
";
    let data = r#"{"mu": 3.5, "A": [[2.0, 0.0], [0.0, 3.0]]}"#;
    let mg = lift(mir, data);
    assert!(
        mg.affine_peel.is_none(),
        "non-Identity parameter transform <offset=mu> must NOT be peeled"
    );
    let z_unc = [0.2, -0.4];
    let z_con = [z_unc[0] + 3.5, z_unc[1] + 3.5];
    let u = [2.0 * z_con[0], 3.0 * z_con[1]];
    let want = ln_normal(u[0], 0.0, 1.0) + ln_normal(u[1], 0.0, 1.0);
    let got = mg.graph.eval_log_density(&z_unc).unwrap();
    assert_rel(got, want, 1e-12, "offset preserved");
}

/// 3. Shadowing `Decl` inside a nested `Block` must not clobber the outer variable `u`
///    nor falsely compose the affine peel.
#[test]
fn shadowing_decl_in_nested_block_does_not_clobber_outer_u() {
    let mir = r"
((functions_block ())
 (input_vars
  ((A <opaque> (SMatrix AoS (Lit Int 2) (Lit Int 2)))
   (Q <opaque> (SMatrix AoS (Lit Int 2) (Lit Int 2)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Lit Int 2) (Lit Int 2)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id Q) (decl_type (Sized (SMatrix AoS (Lit Int 2) (Lit Int 2)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Lit Int 2)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id u)
    (decl_type (Sized (SVector AoS (Lit Int 2))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Var A) (Var z))))))
   (Block
    ((Decl (decl_adtype AutoDiffable) (decl_id u)
      (decl_type (Sized (SVector AoS (Lit Int 2))))
      (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Var Q) (Var u))))))
     (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf false) AoS) ((Indexed (Var u) ((Single (Lit Int 1)))) (Lit Real 0.0) (Lit Real 1.0))))))
   (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf false) AoS) ((Var u) (Lit Real 0.0) (Lit Real 2.0))))))
 (output_vars
  ((z <opaque> ((out_constrained_st (SVector AoS (Lit Int 2)))
                (out_unconstrained_st (SVector AoS (Lit Int 2)))
                (out_block Parameters)
                (out_trans Identity))))))
";
    let a = [[2.0, 0.0], [0.0, 3.0]];
    let q = [[4.0, 1.0], [0.0, 5.0]];
    let data = format!(r#"{{"A": {a:?}, "Q": {q:?}}}"#);
    let mg = lift(mir, &data);
    let peel = mg.affine_peel.as_ref().expect("first peel valid");
    assert_eq!(peel.matrix_a, vec![2.0, 0.0, 0.0, 3.0]);
    // Outer u = [u0, u1]; inner shadowed u_inner = Q * u => u_inner[0] = 4*u0 + u1.
    let u = [0.4, -0.8];
    let want = ln_normal(4.0 * u[0] + u[1], 0.0, 1.0)
        + ln_normal(u[0], 0.0, 2.0)
        + ln_normal(u[1], 0.0, 2.0);
    let got = mg.graph.eval_log_density(&u).unwrap();
    assert_rel(got, want, 1e-12, "outer u preserved");
}

/// 4. Overloaded Stan user functions `adjust(real)` + `adjust(int)` must be marked ambiguous
///    and lowered conservatively as an `OpaqueLeaf` over all argument slot dependencies.
#[test]
fn overloaded_user_function_lowers_to_opaque_leaf() {
    let mir = r"
((functions_block
  (((fdrt (ReturnType UReal)) (fdname adjust) (fdsuffix FnPlain)
    (fdargs ((AutoDiffable x UReal)))
    (fdbody (Block ((Return (FunApp (StanLib Times__ FnPlain AoS) ((Lit Real 2.0) (Var x)))))))
    (fdloc <opaque>))
   ((fdrt (ReturnType UReal)) (fdname adjust) (fdsuffix FnPlain)
    (fdargs ((DataOnly k UInt)))
    (fdbody (Block ((Return (Lit Real 0.0)))))
    (fdloc <opaque>))))
 (input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id x) (decl_type (Sized SReal)) (initialize Default))
   (TargetPE (FunApp (UserDefined adjust FnPlain) ((Var x))) SCALAR_TARGET)
   (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf false) AoS) ((Var x) (Lit Real 0.0) (Lit Real 1.0))))))
 (output_vars
  ((x <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity))))))
";
    let mg = lift(mir, "{}");
    assert_eq!(
        mg.lift_level,
        LiftLevel::L1,
        "overloaded user fn must NOT silently pick last overload (would drop 2*x term!)"
    );
    let opaque_scopes: Vec<Vec<usize>> = mg
        .graph
        .factors()
        .iter()
        .filter(|f| is_opaque(&f.kind))
        .map(|f| f.scope.clone())
        .collect();
    assert_eq!(opaque_scopes, vec![vec![0]]);
}

/// 5. `_lp` user function inside a budget-exhausted 1,000,000-iteration loop must emit an
///    opaque remainder touching all dependencies (including `z[2], z[3]`).
#[test]
fn lp_function_in_budget_exhausted_loop_emits_opaque_remainder() {
    let mir = r"
((functions_block
  (((fdrt Void) (fdname bump_lp) (fdsuffix FnPlain)
    (fdargs ((AutoDiffable a UReal) (AutoDiffable b UReal)))
    (fdbody (Block ((TargetPE (FunApp (StanLib Plus__ FnPlain AoS) ((Var a) (Var b)))))))
    (fdloc <opaque>))))
 (input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Lit Int 4)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id acc) (decl_type (Sized SReal)) (initialize (Assign (Lit Real 0.0))))
   (For (loopvar k) (lower (Lit Int 1)) (upper (Lit Int 1000000))
    (body
     (Block
      ((Assignment ((LVariable acc) ()) UReal
        (FunApp (StanLib Plus__ FnPlain AoS) ((Var acc) (Indexed (Var z) ((Single (Lit Int 1)))))))
       (IfElse
        (FunApp (StanLib Equals__ FnPlain AoS) ((Var k) (Lit Int 1000000)))
        (NRFunApp (UserDefined bump_lp FnPlain)
         ((Indexed (Var z) ((Single (Lit Int 2))))
          (Indexed (Var z) ((Single (Lit Int 3))))))
        ())))))
   (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf false) AoS) ((Var z) (Lit Real 0.0) (Lit Real 1.0))))))
 (output_vars
  ((z <opaque> ((out_constrained_st (SVector AoS (Lit Int 4))) (out_unconstrained_st (SVector AoS (Lit Int 4))) (out_block Parameters) (out_trans Identity))))))
";
    let mg = lift(mir, "{}");
    assert_eq!(
        mg.lift_level,
        LiftLevel::L1,
        "budget-exhausted loop calling bump_lp must NOT silently drop target side effects"
    );
    let opaque_factors: Vec<_> = mg
        .graph
        .factors()
        .iter()
        .filter(|f| is_opaque(&f.kind))
        .collect();
    assert!(!opaque_factors.is_empty(), "must emit opaque remainder");
    assert!(
        opaque_factors
            .iter()
            .any(|f| f.scope.contains(&1) && f.scope.contains(&2)),
        "opaque remainder must cover z[2] (slot 1) and z[3] (slot 2), got {:?}",
        opaque_factors.iter().map(|f| &f.scope).collect::<Vec<_>>()
    );
}

/// 6. 30,000-iteration scalar accumulator on a 2 MiB thread stack must trip the depth circuit
///    breaker cleanly without stack overflow.
#[test]
fn scalar_accumulator_30000_iters_does_not_overflow_2mb_stack() {
    let mir = r"
((functions_block ())
 (input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id x) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id a) (decl_type (Sized SReal)) (initialize (Assign (Lit Real 0.0))))
   (For (loopvar k) (lower (Lit Int 1)) (upper (Lit Int 30000))
    (body
     (Block
      ((Assignment ((LVariable a) ()) UReal
        (FunApp (StanLib Plus__ FnPlain AoS) ((Var a) (Var x))))))))
   (TargetPE (Var a) SCALAR_TARGET)))
 (output_vars
  ((x <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity))))))
";
    let handle = std::thread::Builder::new()
        .name("ir-2mb-stack".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let mg = lift(mir, "{}");
            assert_eq!(mg.lift_level, LiftLevel::L1);
            assert!(
                mg.graph.factors().iter().any(|f| is_opaque(&f.kind)),
                "deep accumulator must trip circuit breaker to opaque leaf"
            );
        })
        .expect("spawn 2 MiB stack thread");
    handle.join().expect("must not stack overflow");
}

/// 7. `AffinePeel::new` and `AffinePeel::after` reject mismatched shift lengths and NaN/Inf.
#[test]
fn affine_peel_validates_shift_and_finiteness() {
    assert!(AffinePeel::new(vec![1.0, 0.0, 0.0, 1.0], vec![0.0], 2, "u").is_none());
    assert!(AffinePeel::new(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, f64::NAN], 2, "u").is_none());
    assert!(AffinePeel::new(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, f64::INFINITY], 2, "u").is_none());
    let good = AffinePeel::new(vec![2.0, 0.0, 0.0, 3.0], vec![1.0, -1.0], 2, "u").unwrap();
    let mut bad = good.clone();
    bad.shift_b = vec![0.0];
    assert!(bad.after(&good).is_none());
    let mut inf_det = good.clone();
    inf_det.log_abs_det_a = f64::INFINITY;
    assert!(inf_det.after(&good).is_none());
}

/// 8. Overloaded `_lp` function in an unused `Decl` (`real unused = bump_lp(w[1] - w[3]);`)
///    must emit an opaque leaf covering `w` so Schur certification is blocked.
#[test]
fn overloaded_lp_in_unused_decl_blocks_schur_certification() {
    let mir = r"
((functions_block
  (((fdrt (ReturnType UReal)) (fdname bump_lp) (fdsuffix FnPlain)
    (fdargs ((DataOnly x UInt)))
    (fdbody (Block ((Return (Lit Real 0.0)))))
    (fdloc <opaque>))
   ((fdrt (ReturnType UReal)) (fdname bump_lp) (fdsuffix FnPlain)
    (fdargs ((AutoDiffable x UReal)))
    (fdbody
     (Block
      ((TargetPE (FunApp (StanLib Times__ FnPlain AoS) ((Lit Real -0.5) (FunApp (StanLib square FnPlain AoS) ((Var x))))) SCALAR_TARGET)
       (Return (Lit Real 0.0)))))
    (fdloc <opaque>))))
 (input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id w) (decl_type (Sized (SVector AoS (Lit Int 5)))) (initialize Default))
   (TargetPE (FunApp (StanLib std_normal_lpdf (FnLpdf false) AoS) ((Var u))))
   (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf false) AoS) ((Var w) (Lit Real 0.0) (FunApp (StanLib exp FnPlain AoS) ((Var u))))))
   (Decl (decl_adtype AutoDiffable) (decl_id unused)
    (decl_type (Sized SReal))
    (initialize
     (Assign
      (FunApp (UserDefined bump_lp FnPlain)
       ((FunApp (StanLib Minus__ FnPlain AoS)
         ((Indexed (Var w) ((Single (Lit Int 1))))
          (Indexed (Var w) ((Single (Lit Int 3)))))))))))))
 (output_vars
  ((u <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity)))
   (w <opaque> ((out_constrained_st (SVector AoS (Lit Int 5))) (out_unconstrained_st (SVector AoS (Lit Int 5))) (out_block Parameters) (out_trans Identity))))))
";
    let mg = lift(mir, "{}");
    assert_eq!(
        mg.lift_level,
        LiftLevel::L1,
        "overloaded bump_lp in unused Decl must downgrade model to L1"
    );
    let opaque_factors: Vec<_> = mg
        .graph
        .factors()
        .iter()
        .filter(|f| is_opaque(&f.kind))
        .collect();
    assert!(!opaque_factors.is_empty(), "must emit opaque leaf");
    assert!(
        opaque_factors
            .iter()
            .any(|f| f.scope.contains(&1) && f.scope.contains(&3)),
        "opaque leaf must cover w[1] (slot 1) and w[3] (slot 3), got {:?}",
        opaque_factors.iter().map(|f| &f.scope).collect::<Vec<_>>()
    );
}

/// 9. Overloaded `_lp` function inside `print(bump_lp(w[1]));` must emit an opaque leaf
///    covering `w` so Schur certification is blocked.
#[test]
fn overloaded_lp_inside_print_blocks_schur_certification() {
    let mir = r"
((functions_block
  (((fdrt (ReturnType UReal)) (fdname bump_lp) (fdsuffix FnPlain)
    (fdargs ((DataOnly x UInt)))
    (fdbody (Block ((Return (Lit Real 0.0)))))
    (fdloc <opaque>))
   ((fdrt (ReturnType UReal)) (fdname bump_lp) (fdsuffix FnPlain)
    (fdargs ((AutoDiffable x UReal)))
    (fdbody
     (Block
      ((TargetPE (FunApp (StanLib Times__ FnPlain AoS) ((Lit Real -0.5) (FunApp (StanLib square FnPlain AoS) ((Var x))))) SCALAR_TARGET)
       (Return (Lit Real 0.0)))))
    (fdloc <opaque>))))
 (input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id w) (decl_type (Sized (SVector AoS (Lit Int 5)))) (initialize Default))
   (TargetPE (FunApp (StanLib std_normal_lpdf (FnLpdf false) AoS) ((Var u))))
   (TargetPE (FunApp (StanLib normal_lpdf (FnLpdf false) AoS) ((Var w) (Lit Real 0.0) (FunApp (StanLib exp FnPlain AoS) ((Var u))))))
   (NRFunApp (CompilerInternal FnPrint)
    ((FunApp (UserDefined bump_lp FnPlain)
      ((Indexed (Var w) ((Single (Lit Int 1))))))))))
 (output_vars
  ((u <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity)))
   (w <opaque> ((out_constrained_st (SVector AoS (Lit Int 5))) (out_unconstrained_st (SVector AoS (Lit Int 5))) (out_block Parameters) (out_trans Identity))))))
";
    let mg = lift(mir, "{}");
    assert_eq!(
        mg.lift_level,
        LiftLevel::L1,
        "overloaded bump_lp inside print() must downgrade model to L1"
    );
    let opaque_factors: Vec<_> = mg
        .graph
        .factors()
        .iter()
        .filter(|f| is_opaque(&f.kind))
        .collect();
    assert!(!opaque_factors.is_empty(), "must emit opaque leaf");
    assert!(
        opaque_factors.iter().any(|f| f.scope.contains(&1)),
        "opaque leaf must cover w[1] (slot 1), got {:?}",
        opaque_factors.iter().map(|f| &f.scope).collect::<Vec<_>>()
    );
}
