//! Regression and adversarial parity tests for `AffinePeel` (`faer::Par::Seq` LU/matmul)
//! and single-parse / lazy-`source_density` `ModelGraph::from_stan_mir`.

#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use numenomics_ir::{AffinePeel, DensityScratch, LiftLevel, ModelGraph};
use serde_json::json;

fn xorshift(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

/// Independent scalar Gauss-Jordan reference solver for parity verification.
fn gauss_jordan_ref(a: &[f64], d: usize) -> (Vec<f64>, f64) {
    let mut aug = vec![0.0; d * 2 * d];
    for i in 0..d {
        aug[i * 2 * d..i * 2 * d + d].copy_from_slice(&a[i * d..(i + 1) * d]);
        aug[i * 2 * d + d + i] = 1.0;
    }
    let mut log_det = 0.0;
    for col in 0..d {
        let piv_row = (col..d)
            .max_by(|&r1, &r2| {
                aug[r1 * 2 * d + col]
                    .abs()
                    .total_cmp(&aug[r2 * 2 * d + col].abs())
            })
            .unwrap();
        for k in 0..(2 * d) {
            aug.swap(col * 2 * d + k, piv_row * 2 * d + k);
        }
        let piv = aug[col * 2 * d + col];
        log_det += piv.abs().ln();
        for k in col..(2 * d) {
            aug[col * 2 * d + k] /= piv;
        }
        for r in 0..d {
            if r != col {
                let f = aug[r * 2 * d + col];
                for k in col..(2 * d) {
                    aug[r * 2 * d + k] -= f * aug[col * 2 * d + k];
                }
            }
        }
    }
    let inv = (0..d)
        .flat_map(|i| aug[i * 2 * d + d..i * 2 * d + 2 * d].iter().copied())
        .collect();
    (inv, log_det)
}

fn residual_inf(a: &[f64], inv: &[f64], d: usize) -> f64 {
    let mut err = 0.0_f64;
    for i in 0..d {
        for j in 0..d {
            let s: f64 = (0..d).map(|k| a[i * d + k] * inv[k * d + j]).sum();
            err = err.max((s - if i == j { 1.0 } else { 0.0 }).abs());
        }
    }
    err
}

fn matmul_ref(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0; d * d];
    for i in 0..d {
        for k in 0..d {
            for j in 0..d {
                out[i * d + j] += a[i * d + k] * b[k * d + j];
            }
        }
    }
    out
}

fn dense_matrix(d: usize, diag_bias: f64, seed: &mut u64) -> (Vec<f64>, Vec<f64>) {
    let scale = 1.0 / (d as f64).sqrt();
    let mut a = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            a[i * d + j] = xorshift(seed) * scale;
        }
        a[i * d + i] += if i % 2 == 0 { diag_bias } else { -diag_bias };
    }
    let b = (0..d).map(|_| 0.3 * xorshift(seed)).collect();
    (a, b)
}

fn to_rows(a: &[f64], d: usize) -> Vec<Vec<f64>> {
    a.chunks_exact(d).map(<[f64]>::to_vec).collect()
}

#[test]
fn model_graph_is_send_sync_clone_debug() {
    fn assert_traits<T: Send + Sync + Clone + std::fmt::Debug>() {}
    assert_traits::<ModelGraph>();
}

#[test]
fn affine_peel_matches_gauss_jordan_across_families_and_conditioning() {
    // Dense matrices across small, medium, and blocked-LU dimensions.
    for &d in &[1usize, 2, 16, 64, 128] {
        let mut seed = 0x9E37_79B9u64 ^ (d as u64);
        let (a, b) = dense_matrix(d, 2.5, &mut seed);
        let peel = AffinePeel::new(a.clone(), b, d, "u").unwrap();
        let (ref_inv, ref_ld) = gauss_jordan_ref(&a, d);
        assert!((peel.log_abs_det_a - ref_ld).abs() < 1e-11 * (1.0 + ref_ld.abs()));
        let inv_diff = peel
            .matrix_a_inv
            .iter()
            .zip(&ref_inv)
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(inv_diff < 1e-11, "d={d} inv_diff={inv_diff}");
        assert!(residual_inf(&a, &peel.matrix_a_inv, d) < 1e-12);
    }

    // Diagonal (cond = 1e10), triangular, and permutation matrices (d = 64).
    let d = 64;
    let mut diag = vec![0.0; d * d];
    let mut tri = vec![0.0; d * d];
    let mut perm = vec![0.0; d * d];
    let mut seed = 42u64;
    let mut diag_ld = 0.0;
    for i in 0..d {
        let s = if i % 3 == 0 { -1.0 } else { 1.0 }
            * 10.0_f64.powf(-10.0 * (i as f64) / ((d - 1) as f64));
        diag[i * d + i] = s;
        diag_ld += s.abs().ln();
        tri[i * d + i] = if i % 2 == 0 { 1.5 } else { -1.25 };
        for j in (i + 1)..d {
            tri[i * d + j] = 0.05 * xorshift(&mut seed);
        }
        perm[i * d + (i * 17 + 5) % d] = 1.0;
    }
    let p_diag = AffinePeel::new(diag.clone(), vec![0.0; d], d, "u").unwrap();
    assert!((p_diag.log_abs_det_a - diag_ld).abs() < 1e-10);
    assert!(residual_inf(&diag, &p_diag.matrix_a_inv, d) < 1e-13);

    let p_tri = AffinePeel::new(tri.clone(), vec![0.0; d], d, "u").unwrap();
    let (_, tri_ld) = gauss_jordan_ref(&tri, d);
    assert!((p_tri.log_abs_det_a - tri_ld).abs() < 1e-11);
    assert!(residual_inf(&tri, &p_tri.matrix_a_inv, d) < 1e-12);

    let p_perm = AffinePeel::new(perm.clone(), vec![0.0; d], d, "u").unwrap();
    assert!(p_perm.log_abs_det_a.abs() < 1e-14);
    assert!(residual_inf(&perm, &p_perm.matrix_a_inv, d) < 1e-14);

    // Dense ill-conditioned A = H1 * diag(1..1e-6) * H2 (d = 32) and large d = 256 spot-check.
    let dc = 32;
    let house = |s: &mut u64| {
        let v: Vec<f64> = (0..dc).map(|_| xorshift(s) + 0.1).collect();
        let n2: f64 = v.iter().map(|x| x * x).sum();
        (0..dc)
            .flat_map(|i| {
                let (v_i, v_ref) = (v[i], &v);
                (0..dc).map(move |j| (if i == j { 1.0 } else { 0.0 }) - 2.0 * v_i * v_ref[j] / n2)
            })
            .collect::<Vec<_>>()
    };
    let (h1, h2) = (house(&mut seed), house(&mut seed));
    let mut sig = vec![0.0; dc * dc];
    let mut want_ld = 0.0;
    for i in 0..dc {
        let s = 10.0_f64.powf(-6.0 * (i as f64) / ((dc - 1) as f64));
        sig[i * dc + i] = s;
        want_ld += s.ln();
    }
    let a_ill = matmul_ref(&matmul_ref(&h1, &sig, dc), &h2, dc);
    let p_ill = AffinePeel::new(a_ill.clone(), vec![0.0; dc], dc, "u").unwrap();
    assert!((p_ill.log_abs_det_a - want_ld).abs() < 1e-7);
    assert!(residual_inf(&a_ill, &p_ill.matrix_a_inv, dc) < 1e-8);

    let (a256, b256) = dense_matrix(256, 3.0, &mut seed);
    let p256 = AffinePeel::new(a256.clone(), b256, 256, "u").unwrap();
    assert!(p256.log_abs_det_a.is_finite());
    for i in [0, 64, 128, 255] {
        for j in 0..256 {
            let s: f64 = (0..256)
                .map(|k| a256[i * 256 + k] * p256.matrix_a_inv[k * 256 + j])
                .sum();
            assert!((s - if i == j { 1.0 } else { 0.0 }).abs() < 1e-11);
        }
    }
}

#[test]
fn affine_peel_rejects_singular_nonfinite_and_bad_composition() {
    assert!(AffinePeel::new(vec![], vec![], 0, "u").is_none());
    assert!(AffinePeel::new(vec![1.0, 0.0, 0.0], vec![0.0, 0.0], 2, "u").is_none());
    assert!(AffinePeel::new(vec![1.0, 0.0, 0.0, 1.0], vec![0.0], 2, "u").is_none());
    for d in [1usize, 2, 64] {
        assert!(AffinePeel::new(vec![0.0; d * d], vec![0.0; d], d, "u").is_none());
    }
    assert!(AffinePeel::new(vec![1.0, 2.0, 2.0, 4.0], vec![0.0, 0.0], 2, "u").is_none());
    assert!(AffinePeel::new(vec![1.0, 1.0, 1.0, 1.0 + 1e-18], vec![0.0, 0.0], 2, "u").is_none());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(AffinePeel::new(vec![bad, 0.0, 0.0, 1.0], vec![0.0, 0.0], 2, "u").is_none());
        assert!(AffinePeel::new(vec![1.0, 0.0, 0.0, 1.0], vec![bad, 0.0], 2, "u").is_none());
    }
    let swap = AffinePeel::new(vec![0.0, 1.0, 1.0, 0.0], vec![0.0, 0.0], 2, "u").unwrap();
    assert!(
        swap.log_abs_det_a.abs() < 1e-14
            && residual_inf(&swap.matrix_a, &swap.matrix_a_inv, 2) < 1e-14
    );

    let p1 = AffinePeel::new(vec![2.0, 1.0, 0.5, 3.0], vec![0.2, -0.4], 2, "u1").unwrap();
    let p2 = AffinePeel::new(vec![1.0, -0.5, 0.25, 2.0], vec![0.7, 0.1], 2, "u2").unwrap();
    let comp = p2.after(&p1).unwrap();
    assert!((comp.log_abs_det_a - (p1.log_abs_det_a + p2.log_abs_det_a)).abs() < 1e-13);
    assert!(residual_inf(&comp.matrix_a, &comp.matrix_a_inv, 2) < 1e-13);
    assert!(
        p2.after(&AffinePeel::new(vec![1.0], vec![0.0], 1, "u3").unwrap())
            .is_none()
    );
}

fn l1_peel_mir(chained: bool) -> String {
    let extra_in = if chained {
        "(A2 <opaque> (SMatrix AoS (Var D) (Var D))) (b2 <opaque> (SVector AoS (Var D)))"
    } else {
        ""
    };
    let extra_prep = if chained {
        "(Decl (decl_adtype DataOnly) (decl_id A2) (decl_type (Sized (SMatrix AoS (Var D) (Var D)))) (initialize Default))
         (Decl (decl_adtype DataOnly) (decl_id b2) (decl_type (Sized (SVector AoS (Var D)))) (initialize Default))"
    } else {
        ""
    };
    let (step2, u_var, b_var) = if chained {
        (
            "(Decl (decl_adtype AutoDiffable) (decl_id u2) (decl_type (Sized (SVector AoS (Var D))))
               (initialize (Assign (FunApp (StanLib Plus__) ((FunApp (StanLib Times__) ((Var A2) (Var u))) (Var b2))))))",
            "u2",
            "b2",
        )
    } else {
        ("", "u", "b")
    };
    format!(
        "((functions_block ())
          (input_vars ((D <opaque> SInt) (A <opaque> (SMatrix AoS (Var D) (Var D)))
                       (b <opaque> (SVector AoS (Var D))) {extra_in}
                       (L <opaque> (SMatrix AoS (Var D) (Var D)))))
          (prepare_data (
            (Decl (decl_adtype DataOnly) (decl_id D) (decl_type (Sized SInt)) (initialize Default))
            (Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Var D) (Var D)))) (initialize Default))
            (Decl (decl_adtype DataOnly) (decl_id b) (decl_type (Sized (SVector AoS (Var D)))) (initialize Default))
            {extra_prep}
            (Decl (decl_adtype DataOnly) (decl_id L) (decl_type (Sized (SMatrix AoS (Var D) (Var D)))) (initialize Default))))
          (log_prob (
            (Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized (SVector AoS (Var D)))) (initialize Unassigned))
            (Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SVector AoS (Var D))))
              (initialize (Assign (FunApp (StanLib Plus__) ((FunApp (StanLib Times__) ((Var A) (Var z))) (Var b))))))
            {step2}
            (TargetPE (FunApp (StanLib std_normal_lupdf) ((Var {u_var}))))
            (TargetPE (FunApp (StanLib multi_student_t_lupdf) ((Var {u_var}) (Lit Real 5.0) (Var {b_var}) (Var L))))))
          (output_vars ((z <opaque> ((out_constrained_st (SVector AoS (Var D)))
                                     (out_unconstrained_st (SVector AoS (Var D)))
                                     (out_block Parameters) (out_trans Identity))))))"
    )
}

#[test]
fn model_graph_l1_peel_chained_singular_and_lazy_source_density_parity() {
    let d = 8;
    let mut seed = 0x5150u64;
    let (a1, b1) = dense_matrix(d, 1.8, &mut seed);
    let (a2, b2) = dense_matrix(d, -1.6, &mut seed);
    // Symmetric positive definite scale matrix for the intentionally density-only L1
    // `multi_student_t` factor.
    let mut s_mat = vec![0.0; d * d];
    for i in 0..d {
        s_mat[i * d + i] = 1.44;
        if i > 0 {
            s_mat[i * d + (i - 1)] = 0.2;
            s_mat[(i - 1) * d + i] = 0.2;
        }
    }
    let z: Vec<f64> = (0..d).map(|i| -0.4 + 0.13 * (i as f64)).collect();
    let mut scratch = DensityScratch::default();

    // Verify both single-step (O(d^2) direct peel match) and 2-step chained L1 peels.
    for (chained, expected_var) in [(false, "u"), (true, "u2")] {
        let data = json!({
            "D": d, "A": to_rows(&a1, d), "b": b1,
            "A2": to_rows(&a2, d), "b2": b2, "L": to_rows(&s_mat, d),
        })
        .to_string();
        let mg = ModelGraph::from_stan_mir(&l1_peel_mir(chained), None, &data).unwrap();
        assert_eq!(mg.lift_level, LiftLevel::L1);
        let peel = mg.affine_peel.as_ref().unwrap();
        assert_eq!(peel.peeled_var, expected_var);

        let u_dens = mg.compile_peeled_density().unwrap().unwrap();
        let mg_clone = mg.clone();
        let z_dens = mg.compile_density().unwrap();
        let z_dens_clone = mg_clone.compile_density().unwrap();

        let u: Vec<f64> = (0..d)
            .map(|i| peel.shift_b[i] + (0..d).map(|j| peel.matrix_a[i * d + j] * z[j]).sum::<f64>())
            .collect();
        let (mut g_u, mut g_z, mut g_clone) = (vec![0.0; d], vec![0.0; d], vec![0.0; d]);
        let lp_u = u_dens.log_density_grad(&u, &mut g_u, &mut scratch);
        let lp_z = z_dens.log_density_grad(&z, &mut g_z, &mut scratch);
        let lp_clone = z_dens_clone.log_density_grad(&z, &mut g_clone, &mut scratch);

        assert_eq!(lp_z.to_bits(), lp_clone.to_bits());
        assert!(
            g_z.iter()
                .zip(&g_clone)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        assert!((lp_u - lp_z).abs() < 1e-12);
        for j in 0..d {
            let want: f64 = (0..d).map(|i| peel.matrix_a[i * d + j] * g_u[i]).sum();
            assert!((g_z[j] - want).abs() < 1e-12);
        }
    }

    // Singular A cleanly disables peeling while lazy unpeeled compile_density still works.
    let mut a_sing = a1;
    a_sing.copy_within(0..d, d);
    let data_sing = json!({
        "D": d, "A": to_rows(&a_sing, d), "b": b1, "L": to_rows(&s_mat, d),
    })
    .to_string();
    let mg_sing = ModelGraph::from_stan_mir(&l1_peel_mir(false), None, &data_sing).unwrap();
    assert!(mg_sing.affine_peel.is_none() && mg_sing.compile_peeled_density().is_none());
    let mut g = vec![0.0; d];
    let lp = mg_sing
        .compile_density()
        .unwrap()
        .log_density_grad(&z, &mut g, &mut scratch);
    assert!(lp.is_finite() && g.iter().all(|x| x.is_finite()));
}
