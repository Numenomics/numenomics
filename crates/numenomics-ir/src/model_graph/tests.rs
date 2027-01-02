use std::collections::BTreeSet;

use super::expr::{expr_slots, simplify_expr};
use super::funnel::strip_guards;
use super::model::compiles_well;
use super::schur::{SchurFactorCache, certify_schur_block};
use super::woodbury::{MAX_WOODBURY_P_DIM, scan_woodbury_normal_rows};
use super::*;
use crate::compiled_density::CompiledDensity;
use crate::compiled_density::DensityScratch;
use crate::graph::{Expr, FactorGraph, FactorKind, LocalTape, TNode, UnOp};
use crate::schema::{SupportConstraint, VarType};
use crate::stan_mir::AffinePeel;

#[test]
fn strip_guards_is_linear_on_shared_dags() {
    // `h[k+1] = (guard(h[k]) + h[k]) + 0.5 * h[k]` has over 3^64 paths but O(64) nodes.
    let mut h = Expr::Slot(0);
    for _ in 0..64 {
        let guard = (h.clone().abs() + Expr::c(1.0)).apply(UnOp::AssertPosFinite);
        h = guard + h.clone() + Expr::c(0.5) * h;
    }
    let stripped = strip_guards(&h);
    let mut tape = LocalTape::new();
    tape.push_expr(&stripped);
    assert!(tape.len() < 64 * 6, "{} nodes", tape.len());
    assert!(
        !tape
            .nodes
            .iter()
            .any(|n| matches!(n, TNode::Un(UnOp::AssertPosFinite, _)))
    );
    assert_eq!(expr_slots(&simplify_expr(&stripped)), [0]);
}

#[test]
fn strip_guards_preserves_in_support_value() {
    let (a, b) = (Expr::Slot(0), Expr::Slot(1).exp());
    let q = a / b.clone();
    let guarded = b.abs().apply(UnOp::AssertPosFinite) + q.clone();
    let at = |s: usize| [1.7, -0.4][s];
    let want = q.eval_f64(&at);
    assert!((guarded.eval_f64(&at) - want).abs() < 1e-15);
    assert!((strip_guards(&guarded).eval_f64(&at) - want).abs() < 1e-15);
    assert_eq!(simplify_expr(&strip_guards(&guarded)), q);
}

fn dense_salt_json(d: usize) -> (Vec<f64>, Vec<f64>, String, String) {
    let mut a = vec![0.0_f64; d * d];
    let mut b = vec![0.0_f64; d];
    for i in 0..d {
        b[i] = 0.25 * ((i as f64) * 0.37).sin() - 0.1;
        for j in 0..d {
            let off = 0.04 * (((i * 7 + j * 13) as f64) * 0.23).sin() / (d as f64).sqrt();
            a[i * d + j] = if i == j {
                1.2 + 0.3 * ((i as f64) * 0.19).cos() + off
            } else {
                off
            };
        }
    }
    let rows: Vec<String> = (0..d)
        .map(|i| {
            let row: Vec<String> = (0..d).map(|j| format!("{}", a[i * d + j])).collect();
            format!("[{}]", row.join(","))
        })
        .collect();
    let b_str: Vec<String> = b.iter().map(|v| format!("{v}")).collect();
    (
        a,
        b,
        format!("[{}]", rows.join(",")),
        format!("[{}]", b_str.join(",")),
    )
}

#[test]
fn peeled_compiled_density_matches_unpeeled_for_salted_bnn_and_funnel() {
    // 1. Salted BNN (P=8, H=10, N=48 => D=90) where `!compiles_well(&mg.graph)` exercises
    //    `lift_density_peeled` directly.
    let (n, p, h) = (48_usize, 8_usize, 10_usize);
    let d = (p + 1) * h;
    let (a, b, a_json, b_json) = dense_salt_json(d);
    let x_rows: Vec<String> = (0..n)
        .map(|i| {
            let row: Vec<String> = (0..p)
                .map(|j| format!("{:.12}", (((i * 11 + j * 5) as f64) * 0.31).sin()))
                .collect();
            format!("[{}]", row.join(","))
        })
        .collect();
    let y_vals: Vec<String> = (0..n)
        .map(|i| format!("{:.12}", ((i as f64) * 0.43).cos()))
        .collect();
    let mir = r"
    ((input_vars
      ((D <opaque> SInt)
       (N <opaque> SInt)
       (P <opaque> SInt)
       (H <opaque> SInt)
       (A <opaque> (SMatrix AoS (Var D) (Var D)))
       (b <opaque> (SVector AoS (Var D)))
       (X <opaque> (SMatrix AoS (Var N) (Var P)))
       (y <opaque> (SVector AoS (Var N)))))
     (prepare_data
      ((Decl (decl_adtype DataOnly) (decl_id D) (decl_type (Sized SInt)) (initialize Default))
       (Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
       (Decl (decl_adtype DataOnly) (decl_id P) (decl_type (Sized SInt)) (initialize Default))
       (Decl (decl_adtype DataOnly) (decl_id H) (decl_type (Sized SInt)) (initialize Default))
       (Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Var D) (Var D)))) (initialize Default))
       (Decl (decl_adtype DataOnly) (decl_id b) (decl_type (Sized (SVector AoS (Var D)))) (initialize Default))
       (Decl (decl_adtype DataOnly) (decl_id X) (decl_type (Sized (SMatrix AoS (Var N) (Var P)))) (initialize Default))
       (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))))
     (log_prob
      ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Var D)))) (initialize Unassigned))
       (Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SVector AoS (Var D))))
        (initialize (Assign (FunApp (StanLib Plus__) ((FunApp (StanLib Times__) ((Var A) (Var z))) (Var b))))))
       (Decl (decl_adtype AutoDiffable) (decl_id W1) (decl_type (Sized (SMatrix AoS (Var P) (Var H))))
        (initialize (Assign (FunApp (StanLib to_matrix)
         ((Indexed (Var u) ((Between (Lit Int 1) (FunApp (StanLib Times__) ((Var P) (Var H))))))
          (Var P) (Var H))))))
       (Decl (decl_adtype AutoDiffable) (decl_id w2) (decl_type (Sized (SVector AoS (Var H))))
        (initialize (Assign (Indexed (Var u)
         ((Between (FunApp (StanLib Plus__) ((FunApp (StanLib Times__) ((Var P) (Var H))) (Lit Int 1))) (Var D)))))))
       (Decl (decl_adtype AutoDiffable) (decl_id hidden) (decl_type (Sized (SMatrix AoS (Var N) (Var H))))
        (initialize (Assign (FunApp (StanLib tanh) ((FunApp (StanLib Times__) ((Var X) (Var W1))))))))
       (Decl (decl_adtype AutoDiffable) (decl_id pred) (decl_type (Sized (SVector AoS (Var N))))
        (initialize (Assign (FunApp (StanLib Times__) ((Var hidden) (Var w2))))))
       (TargetPE (FunApp (StanLib normal_lpdf) ((Var u) (Lit Real 0.0) (Lit Real 1.0))))
       (TargetPE (FunApp (StanLib normal_lpdf) ((Var y) (Var pred) (Lit Real 0.5))))))
     (output_vars
      ((z <opaque> ((out_unconstrained_st (SVector AoS (Var D)))
           (out_constrained_st (SVector AoS (Var D)))
           (out_block Parameters)
           (out_trans Identity))))))
    ";
    let data = format!(
        r#"{{"D":{d},"N":{n},"P":{p},"H":{h},"A":{a_json},"b":{b_json},"X":[{}],"y":[{}]}}"#,
        x_rows.join(","),
        y_vals.join(",")
    );
    let mg = ModelGraph::from_stan_mir(mir, None, &data).unwrap();
    assert!(mg.affine_peel.is_some());
    assert!(
        !compiles_well(&mg.graph),
        "salted BNN must exercise lift_density_peeled"
    );
    let z_density = mg.compile_density().unwrap();
    let u_density = mg.compile_peeled_density().unwrap().unwrap();
    assert!(
        u_density.stats().operations < z_density.stats().operations,
        "peeled BNN should omit the leading affine matvec ops: {} vs {}",
        u_density.stats().operations,
        z_density.stats().operations
    );

    let mut sc = DensityScratch::default();
    let z: Vec<f64> = (0..d)
        .map(|i| 0.3 * ((i as f64) * 0.41).sin() - 0.05)
        .collect();
    let mut u = vec![0.0; d];
    for i in 0..d {
        u[i] = b[i] + (0..d).map(|j| a[i * d + j] * z[j]).sum::<f64>();
    }
    let mut grad_z = vec![0.0; d];
    let mut grad_u = vec![0.0; d];
    let lp_z = z_density.log_density_grad(&z, &mut grad_z, &mut sc);
    let lp_u = u_density.log_density_grad(&u, &mut grad_u, &mut sc);
    assert!((lp_z - lp_u).abs() < 1e-11, "lp_z={lp_z} vs lp_u={lp_u}");
    for j in 0..d {
        let expected_gz: f64 = (0..d).map(|i| a[i * d + j] * grad_u[i]).sum();
        assert!(
            (grad_z[j] - expected_gz).abs() < 1e-11,
            "grad[{j}]: {} vs {expected_gz}",
            grad_z[j]
        );
    }
}

#[test]
fn from_lifted_factor_graph_builds_peeled_density_lazily() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let make_peel = || {
        AffinePeel::new(vec![1.0, 0.2, 0.0, 1.5], vec![0.1, -0.3], 2, "u")
            .expect("valid 2x2 AffinePeel")
    };

    let make_direct_graph = || {
        let mut g = FactorGraph::new();
        let u = g.add_block("u", VarType::Continuous, &[2], false).unwrap();
        let u0 = g.var(u, 0);
        let u1 = g.var(u, 1);
        g.add_factor("p0", FactorKind::StdNormal, &[u0]).unwrap();
        g.add_factor("p1", FactorKind::StdNormal, &[u1]).unwrap();
        g
    };

    // 1. No affine peel -> closure is never invoked AND unpeeled graph compilation is
    //    deferred lazily via `OnceLock` until `compile_density()` is requested.
    let calls = AtomicUsize::new(0);
    let mg_no_peel =
        ModelGraph::from_lifted_factor_graph("num", make_direct_graph(), None, false, || {
            calls.fetch_add(1, Ordering::SeqCst);
            None
        });
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(mg_no_peel.compile_peeled_density().is_none());
    assert!(
        mg_no_peel.graph_compiled_density.get().is_none(),
        "unpeeled graph density must NOT be compiled eagerly in from_lifted_factor_graph"
    );
    let mg_no_peel_clone = mg_no_peel.clone();
    assert_eq!(
        mg_no_peel.density_audit_provenance(false),
        DensityAuditProvenance::DirectFromGraph
    );
    assert!(
        mg_no_peel.graph_compiled_density.get().is_some(),
        "density_audit_provenance(false) lazily populates the OnceLock cache"
    );
    assert!(
        mg_no_peel_clone.graph_compiled_density.get().is_some(),
        "clones share the lazily compiled OnceLock entry"
    );
    assert!(mg_no_peel.compile_density().is_ok());

    // Non-elementwise block graph (Ordered) reports Unverified without compiling.
    let mut g_ordered = FactorGraph::new();
    let ord = g_ordered
        .add_block(
            "ord",
            VarType::Constrained(SupportConstraint::Ordered),
            &[2],
            false,
        )
        .unwrap();
    let o0 = g_ordered.var(ord, 0);
    g_ordered
        .add_factor("p0", FactorKind::StdNormal, &[o0])
        .unwrap();
    let mg_ordered = ModelGraph::from_lifted_factor_graph("num", g_ordered, None, false, || None);
    assert!(mg_ordered.graph_compiled_density.get().is_none());
    assert_eq!(
        mg_ordered.density_audit_provenance(false),
        DensityAuditProvenance::Unverified
    );
    assert!(
        mg_ordered.graph_compiled_density.get().is_none(),
        "non-elementwise block short-circuits to Unverified without invoking compiler"
    );
    assert!(mg_ordered.compile_density().is_err());
    assert_eq!(
        mg_ordered.density_audit_provenance(false),
        DensityAuditProvenance::Unverified
    );

    // 2. Affine peel + direct-compilable graph -> closure is NOT invoked.
    let calls = AtomicUsize::new(0);
    let mg_direct = ModelGraph::from_lifted_factor_graph(
        "num",
        make_direct_graph(),
        Some(make_peel()),
        false,
        || {
            calls.fetch_add(1, Ordering::SeqCst);
            None
        },
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "lazy peeled density builder must NOT run when the direct graph compiles"
    );
    assert!(mg_direct.compiled_density_from_graph(true));
    let direct_cd = mg_direct
        .compile_peeled_density()
        .expect("peeled density present")
        .expect("direct graph compiles");

    // 3. Affine peel + non-compilable graph (OpaqueLeaf) -> closure IS invoked as fallback.
    let mut g_opaque = make_direct_graph();
    let op_args = vec![Expr::slot(0), Expr::slot(1)];
    g_opaque
        .add_factor(
            "opaque",
            FactorKind::OpaqueLeaf(crate::graph::OpaqueLeafSpec {
                name: "custom_opaque".into(),
                handle: None,
            }),
            &op_args,
        )
        .unwrap();
    assert!(!compiles_well(&g_opaque));

    let fallback_cd = CompiledDensity::compile(&make_direct_graph()).unwrap();
    let calls = AtomicUsize::new(0);
    let mg_fallback =
        ModelGraph::from_lifted_factor_graph("num", g_opaque, Some(make_peel()), false, || {
            calls.fetch_add(1, Ordering::SeqCst);
            Some(fallback_cd)
        });
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "lazy peeled density builder MUST run once when fallback triggers"
    );
    assert!(!mg_fallback.compiled_density_from_graph(true));
    let used_cd = mg_fallback
        .compile_peeled_density()
        .expect("peeled fallback present")
        .expect("peeled fallback ok");
    let mut sc = DensityScratch::default();
    let u = [0.4, -0.7];
    let mut g1 = [0.0; 2];
    let mut g2 = [0.0; 2];
    assert_eq!(
        direct_cd.log_density_grad(&u, &mut g1, &mut sc).to_bits(),
        used_cd.log_density_grad(&u, &mut g2, &mut sc).to_bits()
    );
    assert_eq!(g1, g2);

    // 4. Affine peel + empty graph + fallback returns None -> closure invoked, returns Err.
    let mut g_empty = FactorGraph::new();
    g_empty
        .add_block("u", VarType::Continuous, &[2], false)
        .unwrap();
    let calls = AtomicUsize::new(0);
    let mg_empty =
        ModelGraph::from_lifted_factor_graph("num", g_empty, Some(make_peel()), false, || {
            calls.fetch_add(1, Ordering::SeqCst);
            None
        });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(!mg_empty.compiled_density_from_graph(true));
    assert!(mg_empty.compile_peeled_density().unwrap().is_err());
}

#[test]
fn woodbury_pass3_finds_valid_block_after_non_qualifying_normal_factors() {
    // dim = 10: log_sigma (0), aux (1), beta[0..8] (2..10).
    // Put 30 non-qualifying Normal factors (all with scope.len() >= 2!) BEFORE
    // 4 qualifying Normal regression rows on beta[0..8]. Early-stop MUST count only
    // qualifying rows, so this valid 4x8 Woodbury block is still extracted.
    let p = 8_usize;
    let n_obs = 4_usize;
    let mut g = FactorGraph::new();
    let lsig_b = g
        .add_block("log_sigma", VarType::Continuous, &[], false)
        .unwrap();
    let aux_b = g.add_block("aux", VarType::Continuous, &[], false).unwrap();
    let beta_b = g
        .add_block("beta", VarType::Continuous, &[p], false)
        .unwrap();
    let lsig = g.var(lsig_b, 0);
    let aux = g.var(aux_b, 0);
    g.add_factor("p_lsig", FactorKind::StdNormal, std::slice::from_ref(&lsig))
        .unwrap();
    g.add_factor("p_aux", FactorKind::StdNormal, std::slice::from_ref(&aux))
        .unwrap();
    for j in 0..p {
        let bj = g.var(beta_b, j);
        g.add_factor(
            format!("p_beta_{j}"),
            FactorKind::StdNormal,
            std::slice::from_ref(&bj),
        )
        .unwrap();
    }

    // 30 non-qualifying Normal factors with scope.len() >= 2 touching only core coords.
    let sigma = lsig.clone().exp();
    for k in 0..10 {
        // Nonlinear mean `aux * log_sigma`: fails `coeffs.len() >= 2`.
        g.add_factor(
            format!("nonqual_nonlin_{k}"),
            FactorKind::Normal,
            &[
                Expr::c(0.1 * f64::from(k)),
                aux.clone() * lsig.clone(),
                Expr::c(1.0),
            ],
        )
        .unwrap();
        // Scale depends on `log_sigma`, mean only linear in `aux`: only 1 linear coord.
        g.add_factor(
            format!("nonqual_single_coord_{k}"),
            FactorKind::Normal,
            &[Expr::c(0.2 * f64::from(k)), aux.clone(), sigma.clone()],
        )
        .unwrap();
        // Negative constant scale: fails `prove_strictly_positive`.
        g.add_factor(
            format!("nonqual_neg_scale_{k}"),
            FactorKind::Normal,
            &[
                Expr::c(0.3 * f64::from(k)),
                aux.clone() + lsig.clone(),
                Expr::c(-1.0),
            ],
        )
        .unwrap();
    }

    // 4 qualifying Normal regression rows on beta[0..8] with shared sigma = exp(log_sigma).
    for i in 0..n_obs {
        let mut lin = Expr::c(0.0);
        for j in 0..p {
            let x_ij = (((i * 7 + j * 11 + 1) as f64) * 0.37).sin();
            lin = lin + Expr::c(x_ij) * g.var(beta_b, j);
        }
        g.add_factor(
            format!("lik_{i}"),
            FactorKind::Normal,
            &[Expr::c(0.5 * (i as f64)), lin, sigma.clone()],
        )
        .unwrap();
    }

    let total_factors = g.factors().len();
    let (rows, scanned) = scan_woodbury_normal_rows(&g, &BTreeSet::new(), g.dim());
    assert_eq!(rows.len(), n_obs);
    assert_eq!(scanned, total_factors);

    let mg = ModelGraph::from_factor_graph("test", g);
    assert_eq!(
        mg.woodbury_blocks.len(),
        1,
        "valid 4x8 Woodbury block must still be extracted after 30 non-qualifying Normal factors"
    );
    assert_eq!(mg.woodbury_blocks[0].n_obs, n_obs);
    assert_eq!(mg.woodbury_blocks[0].p_dim, p);
}

#[test]
fn woodbury_pass3_early_stops_at_dim_and_max_woodbury_p_dim() {
    // Case A: dim = 8 <= MAX_WOODBURY_P_DIM; 5 non-qualifying Normal factors followed by
    // 200 qualifying Normal rows -> must stop immediately on the 8th qualifying row.
    let p = 7_usize;
    let mut g = FactorGraph::new();
    let lsig_b = g
        .add_block("log_sigma", VarType::Continuous, &[], false)
        .unwrap();
    let beta_b = g
        .add_block("beta", VarType::Continuous, &[p], false)
        .unwrap();
    let lsig = g.var(lsig_b, 0);
    let sigma = lsig.clone().exp();
    g.add_factor("p_lsig", FactorKind::StdNormal, std::slice::from_ref(&lsig))
        .unwrap();
    for j in 0..p {
        let bj = g.var(beta_b, j);
        g.add_factor(
            format!("p_beta_{j}"),
            FactorKind::StdNormal,
            std::slice::from_ref(&bj),
        )
        .unwrap();
    }
    let n_priors = g.factors().len();
    for k in 0..5 {
        g.add_factor(
            format!("nonqual_{k}"),
            FactorKind::Normal,
            &[
                Expr::c(0.0),
                g.var(beta_b, 0) * g.var(beta_b, 1),
                Expr::c(1.0),
            ],
        )
        .unwrap();
    }
    for i in 0..200_u32 {
        let mu = Expr::c(1.0 + 0.01 * f64::from(i)) * g.var(beta_b, 0)
            + Expr::c(0.5 - 0.01 * f64::from(i)) * g.var(beta_b, 1);
        g.add_factor(
            format!("qual_{i}"),
            FactorKind::Normal,
            &[Expr::c(f64::from(i)), mu, sigma.clone()],
        )
        .unwrap();
    }

    let dim = g.dim();
    assert_eq!(dim, 8);
    let (rows, scanned) = scan_woodbury_normal_rows(&g, &BTreeSet::new(), dim);
    assert_eq!(rows.len(), 0, "early-stopped scan must discard rows");
    assert_eq!(
        scanned,
        n_priors + 5 + dim,
        "must stop on the exact dim-th qualifying row instead of scanning all 200 rows"
    );
    let mg = ModelGraph::from_factor_graph("test", g);
    assert_eq!(mg.woodbury_blocks.len(), 0);

    // Case B: dim = 300 > MAX_WOODBURY_P_DIM (256); 3 non-qualifying + 320 qualifying rows
    // -> must stop early at MAX_WOODBURY_P_DIM qualifying rows.
    let mut g_big = FactorGraph::new();
    let lsig_b = g_big
        .add_block("log_sigma", VarType::Continuous, &[], false)
        .unwrap();
    let beta_b = g_big
        .add_block("beta", VarType::Continuous, &[299], false)
        .unwrap();
    let sigma_big = g_big.var(lsig_b, 0).exp();
    for k in 0..3 {
        g_big
            .add_factor(
                format!("nonqual_{k}"),
                FactorKind::Normal,
                &[
                    Expr::c(0.0),
                    g_big.var(beta_b, 0) * g_big.var(beta_b, 1),
                    Expr::c(1.0),
                ],
            )
            .unwrap();
    }
    for i in 0..320_u32 {
        let mu = Expr::c(1.0) * g_big.var(beta_b, 0) + Expr::c(2.0) * g_big.var(beta_b, 1);
        g_big
            .add_factor(
                format!("qual_{i}"),
                FactorKind::Normal,
                &[Expr::c(f64::from(i)), mu, sigma_big.clone()],
            )
            .unwrap();
    }
    assert_eq!(g_big.dim(), 300);
    let max_rows = g_big.dim().min(MAX_WOODBURY_P_DIM);
    let (rows_big, scanned_big) = scan_woodbury_normal_rows(&g_big, &BTreeSet::new(), max_rows);
    assert_eq!(rows_big.len(), 0);
    assert_eq!(scanned_big, 3 + MAX_WOODBURY_P_DIM);
    let mg_big = ModelGraph::from_factor_graph("test", g_big);
    assert_eq!(mg_big.woodbury_blocks.len(), 0);
}

#[test]
fn schur_triangular_unit_propagation_certifies_full_rank_and_rejects_underdetermined() {
    // 1. Upper-triangular 4-variable prior (like Thin-QR `R_ast^{-1} @ theta`):
    //    row 3 has 1 var, row 2 has 2, row 1 has 3, row 0 has 4 -> provably SPD.
    let mut g_tri = FactorGraph::new();
    let theta = g_tri
        .add_block("theta", VarType::Continuous, &[4], true)
        .unwrap();
    let log_sig = g_tri
        .add_block("log_sig", VarType::Continuous, &[], false)
        .unwrap();
    let sig = g_tri.var(log_sig, 0).exp();
    g_tri
        .add_factor(
            "prior_sig",
            FactorKind::Normal,
            &[g_tri.var(log_sig, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    let r_rows: [&[(usize, f64)]; 4] = [
        &[(0, 1.1), (1, -0.3), (2, 0.2), (3, -0.15)],
        &[(1, 0.9), (2, 0.4), (3, -0.25)],
        &[(2, 1.3), (3, 0.5)],
        &[(3, 0.8)],
    ];
    for (row_idx, terms) in r_rows.iter().enumerate() {
        let lin = terms
            .iter()
            .map(|&(j, c)| Expr::c(c) * g_tri.var(theta, j))
            .reduce(|a, b| a + b)
            .unwrap();
        g_tri
            .add_factor(
                format!("r_prior_{row_idx}"),
                FactorKind::Normal,
                &[lin, Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
    }
    g_tri
        .add_factor(
            "lik",
            FactorKind::Normal,
            &[
                Expr::c(0.5),
                g_tri.var(theta, 0)
                    + g_tri.var(theta, 1)
                    + g_tri.var(theta, 2)
                    + g_tri.var(theta, 3),
                sig,
            ],
        )
        .unwrap();
    let mg_tri = ModelGraph::from_factor_graph("test", g_tri);
    assert_eq!(
        mg_tri.schur_blocks.len(),
        1,
        "full-rank triangular prior must certify SPD Schur block"
    );
    assert_eq!(mg_tri.schur_blocks[0].elim_coords, vec![0, 1, 2, 3]);
    assert!(mg_tri.schur_blocks[0].sparse_prec_exprs.is_some());

    // 2. Underdetermined negative control: only 2 factors on 3 variables
    //    (`x[0] ~ N(0, 1)` and `x[0] + x[1] + x[2] ~ N(0, 1)`) -> rank 2, singular -> reject.
    let mut g_sing = FactorGraph::new();
    let x = g_sing
        .add_block("x", VarType::Continuous, &[3], true)
        .unwrap();
    let hyper = g_sing
        .add_block("hyper", VarType::Continuous, &[], false)
        .unwrap();
    g_sing
        .add_factor(
            "prior_hyper",
            FactorKind::Normal,
            &[g_sing.var(hyper, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    g_sing
        .add_factor(
            "f0",
            FactorKind::Normal,
            &[g_sing.var(x, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    g_sing
        .add_factor(
            "f_sum",
            FactorKind::Normal,
            &[
                g_sing.var(x, 0) + g_sing.var(x, 1) + g_sing.var(x, 2),
                g_sing.var(hyper, 0),
                Expr::c(1.0),
            ],
        )
        .unwrap();
    let mg_sing = ModelGraph::from_factor_graph("test", g_sing);
    assert!(
        mg_sing.schur_blocks.is_empty(),
        "underdetermined rank-deficient 3-var block must fail closed"
    );
}

#[test]
fn diagonal_schur_rejects_cancelled_normal_coefficient_singular_precision() {
    // Counterexample: `x[0] ~ Normal(x[0], 1)` has residual `x[0] - x[0] = 0`, giving
    // singular diagonal precision `diag(0, 1)`. Diagonal certification must reject `x[0]`.
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[2], true).unwrap();
    let h = g.add_block("h", VarType::Continuous, &[], false).unwrap();
    g.add_factor(
        "prior_h",
        FactorKind::Normal,
        &[g.var(h, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "cancelled_x0",
        FactorKind::Normal,
        &[g.var(x, 0), g.var(x, 0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "valid_x1",
        FactorKind::Normal,
        &[g.var(x, 1), g.var(h, 0), Expr::c(1.0)],
    )
    .unwrap();

    let mut cache = SchurFactorCache::new(&g);
    assert!(
        certify_schur_block(&g, &[0, 1], &mut cache, true).is_none(),
        "diagonal block [0, 1] with cancelled x[0] precision must be rejected"
    );
    assert!(
        certify_schur_block(&g, &[0], &mut cache, true).is_none(),
        "single cancelled coordinate [0] must be rejected"
    );
    assert!(
        certify_schur_block(&g, &[1], &mut cache, true).is_some(),
        "valid non-cancelled coordinate [1] must still certify"
    );
    let mg = ModelGraph::from_factor_graph("test", g);
    assert!(
        mg.schur_blocks.iter().all(|b| !b.elim_coords.contains(&0)),
        "ModelGraph must never include cancelled coordinate x[0] in any Schur block"
    );
}

#[test]
fn diagonal_schur_rejects_opposing_linear_gaussian_columns_on_repeated_coord() {
    use crate::graph::{LinearGaussianSpec, NoiseKind, OffsetKind};

    // Two LinearGaussian columns targeting the same coordinate `x[0]` with opposing
    // row coefficients (`+1 * x[0] + (-1) * x[0] = 0` in every row) yield zero precision
    // on `x[0]`; Schur certification must reject `x[0]`.
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[2], true).unwrap();
    let h = g.add_block("h", VarType::Continuous, &[], false).unwrap();
    g.add_factor(
        "prior_h",
        FactorKind::Normal,
        &[g.var(h, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    let lg = LinearGaussianSpec {
        y: vec![0.5, -0.3],
        design: vec![1.0, -1.0, 2.0, -2.0],
        n: 2,
        p: 2,
        offset: OffsetKind::None,
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    g.add_factor(
        "cancelled_lg",
        FactorKind::LinearGaussian(Box::new(lg)),
        &[g.var(x, 0), g.var(x, 0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "valid_x1",
        FactorKind::Normal,
        &[g.var(x, 1), g.var(h, 0), Expr::c(1.0)],
    )
    .unwrap();

    let mut cache = SchurFactorCache::new(&g);
    assert!(
        certify_schur_block(&g, &[0, 1], &mut cache, true).is_none(),
        "block [0, 1] with opposing LinearGaussian columns on x[0] must be rejected"
    );
    assert!(
        certify_schur_block(&g, &[0], &mut cache, true).is_none(),
        "single cancelled LinearGaussian coordinate [0] must be rejected"
    );
    assert!(
        certify_schur_block(&g, &[1], &mut cache, true).is_some(),
        "valid coordinate [1] must still certify"
    );
}
