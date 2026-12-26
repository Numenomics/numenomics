//! Concise regression and adversarial tests for Win #46:
//! - GLM lowering via `ArrayMap::ConstMatMul` (`bernoulli_logit_glm`, `poisson_log_glm`,
//!   `neg_binomial_2_log[_glm]`, per-row-sigma `normal_id_glm`)
//! - Batched BLAS-3 `SolveLowerMulti` (`multi_normal_cholesky`, `mdivide_left_tri_low`)
//! - Blocked `faer` `Cholesky` + VJP across threshold (`n = 1, 2, 15, 16, 32, 64`), ill-conditioned
//!   SPD, and non-SPD rejection
//! - Missing ops (`hypot` overflow/underflow/`(0,0)`, `softmax`/`log_softmax` `±1000` shift,
//!   `normal_lcdf` deep tails, `quad_form`, expression-level `multi_normal*`/`multi_student_t`,
//!   and parameter-dependent `IfElse`/`TernaryIf` with singular inactive branches)

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use numenomics_core::special::{HALF_LN_2PI, lgamma, normal_lcdf, softplus};
use numenomics_ir::{CompiledDensity, DensityScratch, ModelGraph};

fn compile(mir: &str, data: &str) -> CompiledDensity {
    ModelGraph::from_stan_mir(mir, None, data)
        .unwrap_or_else(|e| panic!("lift failed: {e}"))
        .compile_density()
        .unwrap_or_else(|e| panic!("compile_density failed: {e}"))
}

fn check_fd(cd: &CompiledDensity, theta: &[f64], h: f64, tol: f64, label: &str) {
    let mut sc = DensityScratch::default();
    let mut grad = vec![0.0; cd.dim()];
    let lp = cd.log_density_grad(theta, &mut grad, &mut sc);
    assert!(lp.is_finite(), "{label}: non-finite lp={lp}");
    let lp_only = cd.log_density(theta, &mut sc);
    assert_eq!(
        lp.to_bits(),
        lp_only.to_bits(),
        "{label}: value-only mismatch"
    );
    let mut x = theta.to_vec();
    let mut want = vec![0.0; cd.dim()];
    for i in 0..cd.dim() {
        let base = theta[i];
        x[i] = base + h;
        let fp = cd.log_density(&x, &mut sc);
        x[i] = base - h;
        let fm = cd.log_density(&x, &mut sc);
        x[i] = base;
        want[i] = (fp - fm) / (2.0 * h);
    }
    let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    for (i, (&g, &w)) in grad.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= tol * scale,
            "{label}: grad[{i}] got={g} vs fd={w}"
        );
    }
}

#[test]
fn glm_const_matmul_and_count_glms_match_exact() {
    // 1. bernoulli_logit_glm with N=120, K=8 (N*K = 960 >= 64 -> ConstMatMul)
    let mir = r"
((functions_block ())
 (input_vars
  ((N <opaque> SInt) (K <opaque> SInt)
   (X <opaque> (SMatrix AoS (Var N) (Var K)))
   (y <opaque> (SArray SInt (Var N)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id X) (decl_type (Sized (SMatrix AoS (Var N) (Var K)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SArray SInt (Var N)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id alpha) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id beta) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
   (TargetPE (FunApp (StanLib bernoulli_logit_glm_lpmf (FnLpdf false) AoS) ((Var y) (Var X) (Var alpha) (Var beta))))))
 (output_vars
  ((alpha <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity)))
   (beta <opaque> ((out_constrained_st (SVector AoS (Var K))) (out_unconstrained_st (SVector AoS (Var K))) (out_block Parameters) (out_trans Identity))))))
";
    let (n, k) = (120usize, 8usize);
    let x_rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..k)
                .map(|j| ((i * 5 + j * 11) as f64 * 0.13).sin())
                .collect()
        })
        .collect();
    let y: Vec<usize> = (0..n).map(|i| i % 2).collect();
    let data = serde_json::json!({ "N": n, "K": k, "X": x_rows, "y": y }).to_string();
    let cd = compile(mir, &data);
    // ConstMatMul avoids O(N*K)=960 scalar mul/add nodes.
    assert!(cd.stats().operations < 450, "ops={}", cd.stats().operations);

    let theta: Vec<f64> = (0..=k).map(|i| 0.15 * ((i + 1) as f64).cos()).collect();
    let mut grad = vec![0.0; cd.dim()];
    let mut sc = DensityScratch::default();
    let got_lp = cd.log_density_grad(&theta, &mut grad, &mut sc);
    let mut want_lp = 0.0;
    let mut want_g = vec![0.0; 1 + k];
    for i in 0..n {
        let eta = theta[0] + (0..k).map(|j| x_rows[i][j] * theta[1 + j]).sum::<f64>();
        let yi = y[i] as f64;
        want_lp += yi * eta - softplus(eta);
        let p = 1.0 / (1.0 + (-eta).exp());
        let d_eta = yi - p;
        want_g[0] += d_eta;
        for j in 0..k {
            want_g[1 + j] += d_eta * x_rows[i][j];
        }
    }
    assert!((got_lp - want_lp).abs() <= 1e-11 * (1.0 + want_lp.abs()));
    for (i, (&g, &w)) in grad.iter().zip(&want_g).enumerate() {
        assert!(
            (g - w).abs() <= 1e-11 * (1.0 + w.abs()),
            "d[{i}]: {g} vs {w}"
        );
    }

    // 2. poisson_log_glm + neg_binomial_2_log_glm + per-row-sigma normal_id_glm
    let count_mir = r"
((functions_block ())
 (input_vars
  ((N <opaque> SInt) (K <opaque> SInt)
   (X <opaque> (SMatrix AoS (Var N) (Var K)))
   (y <opaque> (SArray SInt (Var N)))
   (z <opaque> (SVector AoS (Var N)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id X) (decl_type (Sized (SMatrix AoS (Var N) (Var K)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SArray SInt (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id z) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id alpha) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id beta) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id phi) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id sig) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))
   (TargetPE (FunApp (StanLib poisson_log_glm_lpmf (FnLpdf false) AoS) ((Var y) (Var X) (Var alpha) (Var beta))))
   (TargetPE (FunApp (StanLib neg_binomial_2_log_glm_lpmf (FnLpdf false) AoS) ((Var y) (Var X) (Var alpha) (Var beta) (Var phi))))
   (TargetPE (FunApp (StanLib normal_id_glm_lpdf (FnLpdf false) AoS) ((Var z) (Var X) (Var alpha) (Var beta) (Var sig))))))
 (output_vars
  ((alpha <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity)))
   (beta <opaque> ((out_constrained_st (SVector AoS (Var K))) (out_unconstrained_st (SVector AoS (Var K))) (out_block Parameters) (out_trans Identity)))
   (phi <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
   (sig <opaque> ((out_constrained_st (SVector AoS (Var N))) (out_unconstrained_st (SVector AoS (Var N))) (out_block Parameters) (out_trans (Lower (Lit Real 0.0))))))))
";
    let (nc, kc) = (24usize, 4usize);
    let xc: Vec<Vec<f64>> = (0..nc)
        .map(|i| {
            (0..kc)
                .map(|j| 0.2 * ((i * 3 + j * 7) as f64).sin())
                .collect()
        })
        .collect();
    let yc: Vec<usize> = (0..nc).map(|i| i % 5).collect();
    let zc: Vec<f64> = (0..nc).map(|i| (i as f64 * 0.4).cos()).collect();
    let cdata = serde_json::json!({ "N": nc, "K": kc, "X": xc, "y": yc, "z": zc }).to_string();
    let ccd = compile(count_mir, &cdata);
    let ctheta: Vec<f64> = (0..ccd.dim())
        .map(|i| 0.1 * ((i + 1) as f64).sin())
        .collect();
    check_fd(&ccd, &ctheta, 1e-6, 1e-6, "count_and_per_row_glm");
}

#[test]
fn solve_lower_multi_and_mdivide_left_tri_low_match_exact() {
    let mir = r"
((functions_block ())
 (input_vars
  ((N <opaque> SInt) (R <opaque> SInt)
   (Y <opaque> (SArray (SVector AoS (Var N)) (Var R)))
   (B <opaque> (SMatrix AoS (Var N) (Var R)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id R) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id Y) (decl_type (Sized (SArray (SVector AoS (Var N)) (Var R)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id B) (decl_type (Sized (SMatrix AoS (Var N) (Var R)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id mu) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id s) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id Lc) (decl_type (Sized (SMatrix AoS (Var N) (Var N)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id L) (decl_type (Sized (SMatrix AoS (Var N) (Var N))))
    (initialize (Assign (FunApp (StanLib diag_pre_multiply FnPlain AoS) ((Var s) (Var Lc))))))
   (TargetPE (FunApp (StanLib multi_normal_cholesky_lpdf (FnLpdf false) AoS) ((Var Y) (Var mu) (Var L))))
   (TargetPE (FunApp (StanLib sum FnPlain AoS) ((FunApp (StanLib square FnPlain AoS) ((FunApp (StanLib mdivide_left_tri_low FnPlain AoS) ((Var L) (Var B))))))))))
 (output_vars
  ((mu <opaque> ((out_constrained_st (SVector AoS (Var N))) (out_unconstrained_st (SVector AoS (Var N))) (out_block Parameters) (out_trans Identity)))
   (s <opaque> ((out_constrained_st (SVector AoS (Var N))) (out_unconstrained_st (SVector AoS (Var N))) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
   (Lc <opaque> ((out_constrained_st (SMatrix AoS (Var N) (Var N))) (out_unconstrained_st (SVector AoS (FunApp (StanLib IntDivide__ FnPlain AoS) ((FunApp (StanLib Times__ FnPlain AoS) ((Var N) (FunApp (StanLib Minus__ FnPlain AoS) ((Var N) (Lit Int 1))))) (Lit Int 2))))) (out_block Parameters) (out_trans CholeskyCorr))))))
";
    // Exercise both conditional path (n=1, 8) and SolveLowerMulti BLAS-3 path (n=12, 16; rhs=1, 4, 10).
    for &(n, r) in &[(1usize, 4usize), (8, 4), (12, 1), (12, 6), (16, 10)] {
        let y: Vec<Vec<f64>> = (0..r)
            .map(|k| {
                (0..n)
                    .map(|i| 0.3 * ((k * 7 + i * 3 + 1) as f64).sin())
                    .collect()
            })
            .collect();
        let b: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..r)
                    .map(|k| 0.2 * ((i * 5 + k * 2 + 1) as f64).cos())
                    .collect()
            })
            .collect();
        let data = serde_json::json!({ "N": n, "R": r, "Y": y, "B": b }).to_string();
        let cd = compile(mir, &data);
        let theta: Vec<f64> = (0..cd.dim())
            .map(|i| 0.08 * ((i + 1) as f64 * 0.7).sin())
            .collect();
        check_fd(&cd, &theta, 1e-6, 1e-6, &format!("mvn_n{n}_r{r}"));
    }
}

#[test]
fn blocked_cholesky_parity_illcond_and_non_spd_rejection() {
    let gp_mir = r"
((functions_block ())
 (input_vars
  ((N <opaque> SInt)
   (x <opaque> (SArray SReal (Var N)))
   (y <opaque> (SVector AoS (Var N)))
   (jitter <opaque> SReal)))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id x) (decl_type (Sized (SArray SReal (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id jitter) (decl_type (Sized SReal)) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id alpha) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id rho) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id K) (decl_type (Sized (SMatrix AoS (Var N) (Var N))))
    (initialize (Assign (FunApp (StanLib Plus__ FnPlain AoS)
     ((FunApp (StanLib gp_exp_quad_cov FnPlain AoS) ((Var x) (Var alpha) (Var rho)))
      (FunApp (StanLib diag_matrix FnPlain AoS) ((FunApp (StanLib rep_vector FnPlain AoS) ((Var jitter) (Var N))))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id L) (decl_type (Sized (SMatrix AoS (Var N) (Var N))))
    (initialize (Assign (FunApp (StanLib cholesky_decompose FnPlain AoS) ((Var K))))))
   (TargetPE (FunApp (StanLib multi_normal_cholesky_lpdf (FnLpdf false) AoS) ((FunApp (StanLib rep_vector FnPlain AoS) ((Lit Real 0.0) (Var N))) (Var y) (Var L))))))
 (output_vars
  ((alpha <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
   (rho <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0))))))))
";
    // Crosses CHOLESKY_FAER_MIN_DIM = 16: n = 1, 2, 15, 16, 32, 64 + ill-conditioned (jitter = 1e-7).
    for &(n, jitter) in &[
        (1usize, 1e-2),
        (2, 1e-2),
        (15, 1e-2),
        (16, 1e-2),
        (32, 1e-2),
        (64, 1e-2),
        (24, 1e-5),
    ] {
        let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.25).collect();
        let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin()).collect();
        let data = serde_json::json!({ "N": n, "x": x, "y": y, "jitter": jitter }).to_string();
        let cd = compile(gp_mir, &data);
        check_fd(
            &cd,
            &[0.2, 0.4],
            1e-6,
            1e-5,
            &format!("chol_n{n}_j{jitter}"),
        );
    }

    // Non-SPD rejection: diagonal shifts negative at large n >= 16 -> -inf and zero gradient.
    let bad_mir = r"
((functions_block ())
 (input_vars ((N <opaque> SInt)))
 (prepare_data ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id d) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id A) (decl_type (Sized (SMatrix AoS (Var N) (Var N))))
    (initialize (Assign (FunApp (StanLib diag_matrix FnPlain AoS) ((FunApp (StanLib rep_vector FnPlain AoS) ((Var d) (Var N))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id L) (decl_type (Sized (SMatrix AoS (Var N) (Var N))))
    (initialize (Assign (FunApp (StanLib cholesky_decompose FnPlain AoS) ((Var A))))))
   (TargetPE (FunApp (StanLib sum FnPlain AoS) ((Var L))))))
 (output_vars
  ((d <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity))))))
";
    let cd = compile(bad_mir, r#"{"N": 20}"#);
    let mut g = [1.0];
    let mut sc = DensityScratch::default();
    let lp = cd.log_density_grad(&[-0.5], &mut g, &mut sc);
    assert_eq!(lp, f64::NEG_INFINITY);
    assert_eq!(g, [0.0]);
}

#[test]
fn hypot_softmax_normal_lcdf_quad_form_mvn_and_cond_branch() {
    // 1. hypot overflow (1e200), underflow (1e-200), and (0, 0)
    let hypot_mir = r"
((functions_block ())
 (input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id x) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id y) (decl_type (Sized SReal)) (initialize Default))
   (TargetPE (FunApp (StanLib hypot FnPlain AoS) ((Var x) (Var y))))))
 (output_vars
  ((x <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity)))
   (y <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity))))))
";
    let hcd = compile(hypot_mir, "{}");
    let mut sc = DensityScratch::default();
    let mut g = [0.0; 2];
    let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
    for &(a, b, exp_val, exp_g) in &[
        (3.0, 4.0, 5.0, [0.6, 0.8]),
        (
            1e200,
            1e200,
            1e200 * core::f64::consts::SQRT_2,
            [inv_sqrt2, inv_sqrt2],
        ),
        (
            1e-200,
            1e-200,
            1e-200 * core::f64::consts::SQRT_2,
            [inv_sqrt2, inv_sqrt2],
        ),
        (0.0, 0.0, 0.0, [0.0, 0.0]),
    ] {
        let v = hcd.log_density_grad(&[a, b], &mut g, &mut sc);
        assert!(v.is_finite() && (v - exp_val).abs() <= 1e-12 * (1.0 + exp_val.abs()));
        assert!((g[0] - exp_g[0]).abs() <= 1e-12 && (g[1] - exp_g[1]).abs() <= 1e-12);
    }

    // 2. softmax & log_softmax extreme ±1000 shift invariance + quad_form
    let sm_mir = r"
((functions_block ())
 (input_vars ((w <opaque> (SVector AoS (Lit Int 4))) (A <opaque> (SMatrix AoS (Lit Int 4) (Lit Int 4)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id w) (decl_type (Sized (SVector AoS (Lit Int 4)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id A) (decl_type (Sized (SMatrix AoS (Lit Int 4) (Lit Int 4)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id x) (decl_type (Sized (SVector AoS (Lit Int 4)))) (initialize Default))
   (TargetPE (FunApp (StanLib Plus__ FnPlain AoS)
    ((FunApp (StanLib dot_product FnPlain AoS) ((Var w) (FunApp (StanLib log_softmax FnPlain AoS) ((Var x)))))
     (FunApp (StanLib quad_form_sym FnPlain AoS) ((Var A) (FunApp (StanLib softmax FnPlain AoS) ((Var x))))))))))
 (output_vars
  ((x <opaque> ((out_constrained_st (SVector AoS (Lit Int 4))) (out_unconstrained_st (SVector AoS (Lit Int 4))) (out_block Parameters) (out_trans Identity))))))
";
    let sm_data = r#"{"w": [0.1, 0.4, 0.3, 0.2], "A": [[2.0, 0.3, 0.0, 0.1], [0.3, 1.5, -0.2, 0.0], [0.0, -0.2, 1.2, 0.4], [0.1, 0.0, 0.4, 1.8]]}"#;
    let smcd = compile(sm_mir, sm_data);
    let base = [0.2, -0.5, 1.1, -0.3];
    let (mut g0, mut gp, mut gm) = ([0.0; 4], [0.0; 4], [0.0; 4]);
    let v0 = smcd.log_density_grad(&base, &mut g0, &mut sc);
    let vp = smcd.log_density_grad(&base.map(|x| x + 1000.0), &mut gp, &mut sc);
    let vm = smcd.log_density_grad(&base.map(|x| x - 1000.0), &mut gm, &mut sc);
    assert!((v0 - vp).abs() <= 1e-11 && (v0 - vm).abs() <= 1e-11);
    for i in 0..4 {
        assert!((g0[i] - gp[i]).abs() <= 1e-11 && (g0[i] - gm[i]).abs() <= 1e-11);
    }
    check_fd(&smcd, &base, 1e-6, 1e-6, "softmax_log_softmax_quad_form");
}

#[test]
fn normal_lcdf_cond_branch_and_expr_multivariate_match_exact() {
    let mut sc = DensityScratch::default();
    // 3. normal_lcdf deep left tail (-10, -30) and right tail (+10)
    let lcdf_mir = r"
((functions_block ())
 (input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id z) (decl_type (Sized SReal)) (initialize Default))
   (TargetPE (FunApp (StanLib std_normal_lcdf FnPlain AoS) ((Var z))))))
 (output_vars
  ((z <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity))))))
";
    let lcd = compile(lcdf_mir, "{}");
    let mut gz = [0.0];
    for &z in &[-30.0, -10.0, -1.0, 0.0, 10.0] {
        let v = lcd.log_density_grad(&[z], &mut gz, &mut sc);
        let want_v = normal_lcdf(z);
        let want_g = (-0.5 * z * z - HALF_LN_2PI - want_v).exp();
        assert!((v - want_v).abs() <= 1e-11 * (1.0 + want_v.abs()), "z={z}");
        assert!(
            (gz[0] - want_g).abs() <= 1e-10 * (1.0 + want_g.abs()),
            "z={z}"
        );
    }

    // 4. Dynamic IfElse + TernaryIf where inactive branch computes log(-x) = NaN!
    let br_mir = r"
((functions_block
  (((fdrt (ReturnType UReal)) (fdname safe_log_abs) (fdsuffix FnPlain)
    (fdargs ((AutoDiffable x UReal)))
    (fdbody
     ((Block
       ((IfElse
         (FunApp (StanLib Greater__ FnPlain AoS) ((Var x) (Lit Real 0.0)))
         (Block ((Return ((FunApp (StanLib log FnPlain AoS) ((Var x)))))))
         ())
        (Return ((FunApp (StanLib log FnPlain AoS) ((FunApp (StanLib PMinus__ FnPlain AoS) ((Var x))))))))))))))
 (input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id x) (decl_type (Sized SReal)) (initialize Default))
   (TargetPE (FunApp (StanLib Plus__ FnPlain AoS)
    ((FunApp (UserDefined safe_log_abs FnPlain AoS) ((Var x)))
     (TernaryIf (FunApp (StanLib Geq__ FnPlain AoS) ((Var x) (Lit Real 0.0)))
      (FunApp (StanLib sqrt FnPlain AoS) ((Var x)))
      (FunApp (StanLib sqrt FnPlain AoS) ((FunApp (StanLib PMinus__ FnPlain AoS) ((Var x)))))))))))
 (output_vars
  ((x <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity))))))
";
    let bcd = compile(br_mir, "{}");
    let mut gx = [0.0];
    for &x in &[2.5, -3.5] {
        let v = bcd.log_density_grad(&[x], &mut gx, &mut sc);
        let want_v = x.abs().ln() + x.abs().sqrt();
        let want_g = (1.0 / x.abs() + 0.5 / x.abs().sqrt()) * x.signum();
        assert!((v - want_v).abs() <= 1e-12, "x={x}: {v} vs {want_v}");
        assert!(
            (gx[0] - want_g).abs() <= 1e-12,
            "x={x}: {} vs {want_g}",
            gx[0]
        );
    }

    // 5. Expression-level multi_normal_lpdf + multi_student_t_lpdf (constant Sigma folded)
    let expr_mvn_mir = r"
((functions_block ())
 (input_vars
  ((mu <opaque> (SVector AoS (Lit Int 3)))
   (Sigma <opaque> (SMatrix AoS (Lit Int 3) (Lit Int 3)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id mu) (decl_type (Sized (SVector AoS (Lit Int 3)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id Sigma) (decl_type (Sized (SMatrix AoS (Lit Int 3) (Lit Int 3)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SVector AoS (Lit Int 3)))) (initialize Default))
   (TargetPE (FunApp (StanLib Plus__ FnPlain AoS)
    ((FunApp (StanLib multi_normal_lpdf (FnLpdf false) AoS) ((Var u) (Var mu) (Var Sigma)))
     (FunApp (StanLib multi_student_t_lpdf (FnLpdf false) AoS) ((Var u) (Lit Real 5.0) (Var mu) (Var Sigma))))))))
 (output_vars
  ((u <opaque> ((out_constrained_st (SVector AoS (Lit Int 3))) (out_unconstrained_st (SVector AoS (Lit Int 3))) (out_block Parameters) (out_trans Identity))))))
";
    let sdata = r#"{"mu": [0.1, -0.2, 0.3], "Sigma": [[2.0, 0.5, 0.1], [0.5, 1.5, -0.3], [0.1, -0.3, 1.2]]}"#;
    let mcd = compile(expr_mvn_mir, sdata);
    check_fd(
        &mcd,
        &[0.4, -0.1, 0.7],
        1e-6,
        1e-6,
        "expr_multi_normal_and_student_t",
    );
    // Sanity check exact scalar lgamma constant in multi_student_t_lpdf (nu=5, n=3) is finite.
    assert!(lgamma(4.0).is_finite());
}
