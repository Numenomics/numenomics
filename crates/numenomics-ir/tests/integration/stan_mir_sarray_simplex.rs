//! Integration tests for `stan_mir`:
//! 1. `SArray` element-kind + slice tracking across `vector`, `row_vector`, `matrix`,
//!    and nested arrays with `matmul`, `transpose`, and indexed assignment (covering
//!    `mv_regression_lkj` and `multinomial_hier` idioms without `BridgeStan` fallback).
//! 2. `Curved::Simplex` (Stan 2.37+ inverse ILR / sum-to-zero softmax + exact
//!    log-Jacobian) across 2D, 3D, higher-D, extreme unconstrained inputs, and
//!    `BridgeStan` 2.9 / Stan 2.39 reference outputs.
//! 3. `dirichlet` prior lowering and `r2d2m2`-shaped models (exact density + gradient
//!    parity, uniform concentration fast path, and invalid/non-parameter rejection).

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use numenomics_core::special::{HALF_LN_2PI, lgamma, log_sum_exp};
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
    assert!(
        grad.iter().all(|g| g.is_finite()),
        "{label}: non-finite grad={grad:?}"
    );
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

/// Analytical Stan 2.37+ inverse ILR simplex transform (`softmax(sum_to_zero_constrain(y))`),
/// log-probabilities `log(phi)`, exact log-Jacobian `0.5 * ln(K) - K * lse(z)`, and pullback
/// from `(d_log_phi, d_phi)` to `d_y`.
fn ref_simplex(y: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let k = y.len() + 1;
    let mut z = vec![0.0; k];
    let mut suffix = 0.0;
    for i in (1..k).rev() {
        let n = i as f64;
        let w = y[i - 1] / (n * (n + 1.0)).sqrt();
        z[i] = suffix - n * w;
        suffix += w;
    }
    z[0] = suffix;
    let lse = log_sum_exp(&z);
    let jac = 0.5 * (k as f64).ln() - (k as f64) * lse;
    let log_phi: Vec<f64> = z.iter().map(|&zi| zi - lse).collect();
    let phi: Vec<f64> = log_phi.iter().map(|&lp| lp.exp()).collect();
    (phi, log_phi, jac)
}

/// Exact analytical gradient of `jac + sum_j (alpha_j - 1) log(phi_j) + sum_j w_j phi_j`
/// with respect to unconstrained `y`.
fn ref_simplex_dirichlet_weighted(y: &[f64], alpha: &[f64], weights: &[f64]) -> (f64, Vec<f64>) {
    let k = y.len() + 1;
    let (phi, log_phi, jac) = ref_simplex(y);
    let dir_lp: f64 = alpha
        .iter()
        .zip(&log_phi)
        .map(|(&a, &lp)| {
            if a.to_bits() == 1.0_f64.to_bits() {
                0.0
            } else {
                (a - 1.0) * lp
            }
        })
        .sum();
    let dot: f64 = weights.iter().zip(&phi).map(|(&w, &p)| w * p).sum();
    let lp = jac + dir_lp + dot;

    // d/dz_j of (0.5 ln K - K lse(z) + sum (a_m - 1)(z_m - lse(z)) + sum w_m phi_m):
    // = (a_j - 1) - (sum_m a_m) * phi_j + phi_j * (w_j - sum_m w_m phi_m).
    let sum_a: f64 = alpha.iter().sum();
    let dz: Vec<f64> = (0..k)
        .map(|j| (alpha[j] - 1.0) - sum_a * phi[j] + phi[j] * (weights[j] - dot))
        .collect();
    // Apply H^T to dz: column i (1-based, 1..k) has +1/sqrt(i(i+1)) on 0..i and -i/sqrt(i(i+1)) at i.
    let mut prefix = dz[0];
    let mut grad = vec![0.0; k - 1];
    for i in 1..k {
        let n = i as f64;
        grad[i - 1] = (prefix - n * dz[i]) / (n * (n + 1.0)).sqrt();
        prefix += dz[i];
    }
    (lp, grad)
}

#[test]
fn sarray_vector_row_vector_matrix_matmul_transpose_compiles_natively() {
    // 1. mv_regression_lkj pattern: array[K] vector[M] beta transposed into matrix rows,
    //    array[J] vector[M] z_u multiplied by L_cov_u, multi_normal_cholesky + lkj_corr_cholesky.
    let mv_lkj_mir = r"
((functions_block ())
 (input_vars
  ((N <opaque> SInt) (J <opaque> SInt) (K <opaque> SInt) (M <opaque> SInt)
   (X <opaque> (SMatrix AoS (Var N) (Var K)))
   (group <opaque> (SArray SInt (Var N)))
   (Y <opaque> (SArray (SVector AoS (Var M)) (Var N)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id J) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id M) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id X) (decl_type (Sized (SMatrix AoS (Var N) (Var K)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id group) (decl_type (Sized (SArray SInt (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id Y) (decl_type (Sized (SArray (SVector AoS (Var M)) (Var N)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id alpha) (decl_type (Sized (SVector AoS (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id beta) (decl_type (Sized (SArray (SVector AoS (Var M)) (Var K)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id tau_u) (decl_type (Sized (SVector AoS (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id L_u) (decl_type (Sized (SMatrix AoS (Var M) (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id z_u) (decl_type (Sized (SArray (SVector AoS (Var M)) (Var J)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id sigma_y) (decl_type (Sized (SVector AoS (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id L_y) (decl_type (Sized (SMatrix AoS (Var M) (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id L_cov_u) (decl_type (Sized (SMatrix AoS (Var M) (Var M))))
    (initialize (Assign (FunApp (StanLib diag_pre_multiply FnPlain AoS) ((Var tau_u) (Var L_u))))))
   (Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SArray (SVector AoS (Var M)) (Var J)))) (initialize Default))
   (For (loopvar j) (lower (Lit Int 1)) (upper (Var J))
    (body (Assignment ((LVariable u) ((Single (Var j))))
     (FunApp (StanLib Times__ FnPlain AoS) ((Var L_cov_u) (Indexed (Var z_u) ((Single (Var j)))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id L_cov_y) (decl_type (Sized (SMatrix AoS (Var M) (Var M))))
    (initialize (Assign (FunApp (StanLib diag_pre_multiply FnPlain AoS) ((Var sigma_y) (Var L_y))))))
   (Decl (decl_adtype AutoDiffable) (decl_id beta_mat) (decl_type (Sized (SMatrix AoS (Var K) (Var M)))) (initialize Default))
   (For (loopvar k) (lower (Lit Int 1)) (upper (Var K))
    (body (Assignment ((LVariable beta_mat) ((Single (Var k))))
     (FunApp (StanLib Transpose__ FnPlain AoS) ((Indexed (Var beta) ((Single (Var k)))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id xb) (decl_type (Sized (SMatrix AoS (Var N) (Var M))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Var X) (Var beta_mat))))))
   (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS) ((Var alpha) (Lit Real 0.0) (Lit Real 2.0))))
   (For (loopvar k) (lower (Lit Int 1)) (upper (Var K))
    (body (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS) ((Indexed (Var beta) ((Single (Var k)))) (Lit Real 0.0) (Lit Real 1.5))))))
   (TargetPE (FunApp (StanLib exponential_lupdf (FnLpdf true) AoS) ((Var tau_u) (Lit Real 1.0))))
   (TargetPE (FunApp (StanLib lkj_corr_cholesky_lupdf (FnLpdf true) AoS) ((Var L_u) (Lit Real 2.0))))
   (For (loopvar j) (lower (Lit Int 1)) (upper (Var J))
    (body (TargetPE (FunApp (StanLib std_normal_lupdf (FnLpdf true) AoS) ((Indexed (Var z_u) ((Single (Var j)))))))))
   (TargetPE (FunApp (StanLib exponential_lupdf (FnLpdf true) AoS) ((Var sigma_y) (Lit Real 1.0))))
   (TargetPE (FunApp (StanLib lkj_corr_cholesky_lupdf (FnLpdf true) AoS) ((Var L_y) (Lit Real 2.0))))
   (For (loopvar i) (lower (Lit Int 1)) (upper (Var N))
    (body (TargetPE (FunApp (StanLib multi_normal_cholesky_lupdf (FnLpdf true) AoS)
     ((Indexed (Var Y) ((Single (Var i))))
      (FunApp (StanLib Plus__ FnPlain AoS)
       ((FunApp (StanLib Plus__ FnPlain AoS)
         ((Var alpha)
          (FunApp (StanLib Transpose__ FnPlain AoS) ((Indexed (Var xb) ((Single (Var i))))))))
        (Indexed (Var u) ((Single (Indexed (Var group) ((Single (Var i)))))))))
      (Var L_cov_y))))))))
 (output_vars
  ((alpha <opaque> ((out_constrained_st (SVector AoS (Var M))) (out_unconstrained_st (SVector AoS (Var M))) (out_block Parameters) (out_trans Identity)))
   (beta <opaque> ((out_constrained_st (SArray (SVector AoS (Var M)) (Var K))) (out_unconstrained_st (SArray (SVector AoS (Var M)) (Var K))) (out_block Parameters) (out_trans Identity)))
   (tau_u <opaque> ((out_constrained_st (SVector AoS (Var M))) (out_unconstrained_st (SVector AoS (Var M))) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
   (L_u <opaque> ((out_constrained_st (SMatrix AoS (Var M) (Var M))) (out_unconstrained_st (SVector AoS (Lit Int 3))) (out_block Parameters) (out_trans CholeskyCorr)))
   (z_u <opaque> ((out_constrained_st (SArray (SVector AoS (Var M)) (Var J))) (out_unconstrained_st (SArray (SVector AoS (Var M)) (Var J))) (out_block Parameters) (out_trans Identity)))
   (sigma_y <opaque> ((out_constrained_st (SVector AoS (Var M))) (out_unconstrained_st (SVector AoS (Var M))) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
   (L_y <opaque> ((out_constrained_st (SMatrix AoS (Var M) (Var M))) (out_unconstrained_st (SVector AoS (Lit Int 3))) (out_block Parameters) (out_trans CholeskyCorr))))))
";
    let (n, j, k, m) = (12usize, 4usize, 2usize, 3usize);
    let x_mat: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..k)
                .map(|c| 0.4 * ((i * 3 + c * 5 + 1) as f64).sin())
                .collect()
        })
        .collect();
    let group: Vec<usize> = (0..n).map(|i| (i % j) + 1).collect();
    let y_arr: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..m)
                .map(|c| 0.5 * ((i * 7 + c * 2 + 1) as f64).cos())
                .collect()
        })
        .collect();
    let data = serde_json::json!({
        "N": n, "J": j, "K": k, "M": m, "X": x_mat, "group": group, "Y": y_arr
    })
    .to_string();
    let cd = compile(mv_lkj_mir, &data);
    // dim = M + K*M + M + M*(M-1)/2 + J*M + M + M*(M-1)/2 = 3+6+3+3+12+3+3 = 33
    assert_eq!(cd.dim(), 33);
    let theta: Vec<f64> = (0..cd.dim())
        .map(|i| 0.15 * ((i + 1) as f64 * 0.7).sin())
        .collect();
    check_fd(&cd, &theta, 1e-6, 1e-6, "mv_regression_lkj_sarray");

    // 2. multinomial_hier pattern: array[P] vector[K-1] beta transposed into beta_mat,
    //    xb = X * beta_mat, categorical_logit over group-indexed array[J] vector[K-1].
    let multi_mir = r"
((functions_block ())
 (input_vars
  ((N <opaque> SInt) (J <opaque> SInt) (P <opaque> SInt) (K <opaque> SInt)
   (X <opaque> (SMatrix AoS (Var N) (Var P)))
   (group <opaque> (SArray SInt (Var N)))
   (y <opaque> (SArray SInt (Var N)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id J) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id P) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id X) (decl_type (Sized (SMatrix AoS (Var N) (Var P)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id group) (decl_type (Sized (SArray SInt (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SArray SInt (Var N)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id mu_a) (decl_type (Sized (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id tau_a) (decl_type (Sized (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id z_a) (decl_type (Sized (SArray (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))) (Var J)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id beta) (decl_type (Sized (SArray (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))) (Var P)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id a) (decl_type (Sized (SArray (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))) (Var J)))) (initialize Default))
   (For (loopvar j) (lower (Lit Int 1)) (upper (Var J))
    (body (Assignment ((LVariable a) ((Single (Var j))))
     (FunApp (StanLib Plus__ FnPlain AoS)
      ((Var mu_a) (FunApp (StanLib EltTimes__ FnPlain AoS) ((Var tau_a) (Indexed (Var z_a) ((Single (Var j)))))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id beta_mat) (decl_type (Sized (SMatrix AoS (Var P) (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))))) (initialize Default))
   (For (loopvar p) (lower (Lit Int 1)) (upper (Var P))
    (body (Assignment ((LVariable beta_mat) ((Single (Var p))))
     (FunApp (StanLib Transpose__ FnPlain AoS) ((Indexed (Var beta) ((Single (Var p)))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id xb) (decl_type (Sized (SMatrix AoS (Var N) (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1))))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Var X) (Var beta_mat))))))
   (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS) ((Var mu_a) (Lit Real 0.0) (Lit Real 1.5))))
   (TargetPE (FunApp (StanLib exponential_lupdf (FnLpdf true) AoS) ((Var tau_a) (Lit Real 1.0))))
   (For (loopvar j) (lower (Lit Int 1)) (upper (Var J))
    (body (TargetPE (FunApp (StanLib std_normal_lupdf (FnLpdf true) AoS) ((Indexed (Var z_a) ((Single (Var j)))))))))
   (For (loopvar p) (lower (Lit Int 1)) (upper (Var P))
    (body (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS) ((Indexed (Var beta) ((Single (Var p)))) (Lit Real 0.0) (Lit Real 1.5))))))
   (For (loopvar i) (lower (Lit Int 1)) (upper (Var N))
    (body
     (Block
      ((Decl (decl_adtype AutoDiffable) (decl_id logits) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
       (Assignment ((LVariable logits) ((Single (Lit Int 1)))) (Lit Real 0.0))
       (For (loopvar c) (lower (Lit Int 1)) (upper (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1))))
        (body (Assignment ((LVariable logits) ((Single (FunApp (StanLib Plus__ FnPlain AoS) ((Var c) (Lit Int 1))))))
         (FunApp (StanLib Plus__ FnPlain AoS)
          ((Indexed (Indexed (Var a) ((Single (Indexed (Var group) ((Single (Var i))))))) ((Single (Var c))))
           (Indexed (Var xb) ((Single (Var i)) (Single (Var c)))))))))
       (TargetPE (FunApp (StanLib categorical_logit_lupmf (FnLpdf true) AoS) ((Indexed (Var y) ((Single (Var i)))) (Var logits))))))))))
 (output_vars
  ((mu_a <opaque> ((out_constrained_st (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1))))) (out_unconstrained_st (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1))))) (out_block Parameters) (out_trans Identity)))
   (tau_a <opaque> ((out_constrained_st (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1))))) (out_unconstrained_st (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1))))) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
   (z_a <opaque> ((out_constrained_st (SArray (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))) (Var J))) (out_unconstrained_st (SArray (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))) (Var J))) (out_block Parameters) (out_trans Identity)))
   (beta <opaque> ((out_constrained_st (SArray (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))) (Var P))) (out_unconstrained_st (SArray (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))) (Var P))) (out_block Parameters) (out_trans Identity))))))
";
    let (nm, jm, pm, km) = (16usize, 4usize, 2usize, 4usize);
    let xm: Vec<Vec<f64>> = (0..nm)
        .map(|i| {
            (0..pm)
                .map(|c| 0.3 * ((i * 5 + c * 3 + 1) as f64).cos())
                .collect()
        })
        .collect();
    let gm: Vec<usize> = (0..nm).map(|i| (i % jm) + 1).collect();
    let ym: Vec<usize> = (0..nm).map(|i| (i % km) + 1).collect();
    let mdata = serde_json::json!({
        "N": nm, "J": jm, "P": pm, "K": km, "X": xm, "group": gm, "y": ym
    })
    .to_string();
    let mcd = compile(multi_mir, &mdata);
    // dim = (K-1) + (K-1) + J*(K-1) + P*(K-1) = 3 + 3 + 12 + 6 = 24
    assert_eq!(mcd.dim(), 24);
    let mtheta: Vec<f64> = (0..mcd.dim())
        .map(|i| 0.12 * ((i + 1) as f64 * 0.9).sin())
        .collect();
    check_fd(&mcd, &mtheta, 1e-6, 1e-6, "multinomial_hier_sarray");

    // 3. Array of matrices + array of row_vectors + nested array of matrices with exact
    //    analytical parity on Stan column-major per-matrix parameter slot order.
    let mat_arr_mir = r"
((functions_block ())
 (input_vars
  ((v <opaque> (SVector AoS (Lit Int 3)))
   (u <opaque> (SVector AoS (Lit Int 2)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id v) (decl_type (Sized (SVector AoS (Lit Int 3)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id u) (decl_type (Sized (SVector AoS (Lit Int 2)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id W) (decl_type (Sized (SArray (SMatrix AoS (Lit Int 2) (Lit Int 3)) (Lit Int 2)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id rv) (decl_type (Sized (SArray (SRowVector AoS (Lit Int 2)) (Lit Int 2)))) (initialize Default))
   (For (loopvar g) (lower (Lit Int 1)) (upper (Lit Int 2))
    (body
     (Block
      ((Decl (decl_adtype AutoDiffable) (decl_id p) (decl_type (Sized (SRowVector AoS (Lit Int 3))))
        (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS)
         ((Indexed (Var rv) ((Single (Var g)))) (Indexed (Var W) ((Single (Var g)))))))))
       (Decl (decl_adtype AutoDiffable) (decl_id q) (decl_type (Sized (SVector AoS (Lit Int 3))))
        (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS)
         ((FunApp (StanLib Transpose__ FnPlain AoS) ((Indexed (Var W) ((Single (Var g)))))) (Var u))))))
       (TargetPE (FunApp (StanLib Times__ FnPlain AoS) ((Var p) (Var v))))
       (TargetPE (FunApp (StanLib dot_product FnPlain AoS) ((Var q) (Var v))))))))))
 (output_vars
  ((W <opaque> ((out_constrained_st (SArray (SMatrix AoS (Lit Int 2) (Lit Int 3)) (Lit Int 2))) (out_unconstrained_st (SArray (SMatrix AoS (Lit Int 2) (Lit Int 3)) (Lit Int 2))) (out_block Parameters) (out_trans Identity)))
   (rv <opaque> ((out_constrained_st (SArray (SRowVector AoS (Lit Int 2)) (Lit Int 2))) (out_unconstrained_st (SArray (SRowVector AoS (Lit Int 2)) (Lit Int 2))) (out_block Parameters) (out_trans Identity))))))
";
    let v_in = [0.7, -1.2, 0.4];
    let u_in = [1.5, -0.3];
    let mat_cd = compile(
        mat_arr_mir,
        &serde_json::json!({ "v": v_in, "u": u_in }).to_string(),
    );
    assert_eq!(mat_cd.dim(), 16);
    // Distinct per-slot values so any row/col transpose bug in parameter layout is caught immediately.
    let theta_m: Vec<f64> = (0..16).map(|i| 0.1 * (f64::from(i) + 1.0)).collect();
    let mut grad_m = vec![0.0; 16];
    let mut sc = DensityScratch::default();
    let got_lp = mat_cd.log_density_grad(&theta_m, &mut grad_m, &mut sc);

    // Exact analytical evaluation: W[g] occupies slots g*6..g*6+6 column-major (entry (r,c) at g*6 + c*2 + r),
    // rv[g] occupies slots 12 + g*2..12 + g*2 + 2.
    let mut want_lp = 0.0;
    let mut want_g = [0.0; 16];
    for g in 0..2 {
        for r in 0..2 {
            for c in 0..3 {
                let w_idx = g * 6 + c * 2 + r;
                let rv_idx = 12 + g * 2 + r;
                // term1: rv[g][r] * W[g][r, c] * v[c]; term2: W[g][r, c] * u[r] * v[c]
                want_lp += (theta_m[rv_idx] + u_in[r]) * theta_m[w_idx] * v_in[c];
                want_g[w_idx] += (theta_m[rv_idx] + u_in[r]) * v_in[c];
                want_g[rv_idx] += theta_m[w_idx] * v_in[c];
            }
        }
    }
    assert!(
        (got_lp - want_lp).abs() <= 1e-13 * (1.0 + want_lp.abs()),
        "lp mismatch: {got_lp} vs {want_lp}"
    );
    for i in 0..16 {
        assert!(
            (grad_m[i] - want_g[i]).abs() <= 1e-13 * (1.0 + want_g[i].abs()),
            "grad[{i}] mismatch: {} vs {}",
            grad_m[i],
            want_g[i]
        );
    }
    check_fd(&mat_cd, &theta_m, 1e-6, 1e-7, "matrix_array_param_layout");
}

#[test]
fn nested_simplex_arrays_keep_independent_jacobians_and_stan_slot_order() {
    // Reduced stanc 2.39 MIR for array[2,2] simplex[K] phi between real a and b.
    // phi[2,1] ~ dirichlet(alpha);
    // target += weights' * phi[1,2] + a * phi[2,2,1] + b;
    let mir = r"
((input_vars ((K _ SInt) (alpha _ (SVector AoS (Var K))) (weights _ (SVector AoS (Var K)))))
 (prepare_data ((Decl (decl_id K)) (Decl (decl_id alpha)) (Decl (decl_id weights))))
 (log_prob
  ((Decl (decl_id a)) (Decl (decl_id phi)) (Decl (decl_id b))
   (TargetPE (FunApp (StanLib dirichlet_lpdf (FnLpdf true) AoS)
     ((Indexed (Var phi) ((Single (Lit Int 2)) (Single (Lit Int 1)))) (Var alpha))))
   (TargetPE (FunApp (StanLib Times__ FnPlain AoS)
     ((FunApp (StanLib Transpose__ FnPlain AoS) ((Var weights)))
      (Indexed (Var phi) ((Single (Lit Int 1)) (Single (Lit Int 2)))))))
   (TargetPE (FunApp (StanLib Times__ FnPlain AoS)
     ((Var a) (Indexed (Var phi) ((Single (Lit Int 2)) (Single (Lit Int 2)) (Single (Lit Int 1)))))))
   (TargetPE (Var b))))
 (output_vars
  ((a _ ((out_block Parameters)))
   (phi _ ((out_block Parameters) (out_trans Simplex)
     (out_constrained_st (SArray (SArray (SVector AoS (Var K)) (Lit Int 2)) (Lit Int 2)))
     (out_unconstrained_st (SArray (SArray (SVector AoS
       (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))) (Lit Int 2)) (Lit Int 2)))))
   (b _ ((out_block Parameters))))))
";
    let data = r#"{"K":3,"alpha":[0.5,2,1.4],"weights":[0.35,-1.1,0.24]}"#;
    let model = ModelGraph::from_stan_mir(mir, None, data).unwrap();
    assert_eq!(model.lift_level, numenomics_ir::LiftLevel::L2);
    let scopes: Vec<_> = model
        .graph
        .factors()
        .iter()
        .filter(|f| f.label.starts_with("jacobian(phi)"))
        .map(|f| f.scope.as_slice())
        .collect();
    assert_eq!(scopes, [&[1, 2], &[3, 4], &[5, 6], &[7, 8]]);

    // BridgeStan 2.9.0 with propto and Jacobian, no fitted offset.
    let x = [0.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, -0.375];
    let expected = [
        0.563_917_890_727_241_9,
        0.647_785_094_711_505_2,
        0.606_705_085_277_738_6,
        0.765_436_966_400_046_7,
        -0.043_432_592_020_516_94,
        -1.060_660_171_779_821_2,
        -0.429_416_662_601_653_45,
        -0.535_226_728_601_950_5,
        -0.616_812_373_709_227_1,
        1.0,
    ];
    let cd = model.compile_density().unwrap();
    assert_eq!(cd.dim(), x.len());
    let mut scratch = DensityScratch::default();
    let mut grad = [0.0; 10];
    let lp = cd.log_density_grad(&x, &mut grad, &mut scratch);
    assert!((lp + 13.739_047_531_003_402).abs() < 1e-12);
    for (g, want) in grad.iter().zip(expected) {
        assert!(((g - want) / want).abs() < 1e-12, "{g} vs {want}");
    }
    check_fd(&cd, &x, 1e-5, 1e-8, "nested simplex");

    // K=1 consumes no coordinates. Above the structural cap the source
    // density must still compile, using the final dimension for K.
    for k in [1, 2, 8, 65] {
        let data = serde_json::json!({"K": k, "alpha": vec![0.5; k], "weights": vec![0.0; k]});
        let cd = compile(mir, &data.to_string());
        assert_eq!(cd.dim(), 2 + 4 * (k - 1));
        let mut y = vec![0.0; cd.dim()];
        let mut grad = vec![0.0; cd.dim()];
        let lp = cd.log_density_grad(&y, &mut grad, &mut scratch);
        let n = k as f64;
        let want = (4.0 * (0.5 - n) + 0.5 * n) * n.ln();
        assert!((lp - want).abs() < 1e-12 * (1.0 + want.abs()));
        assert!((grad[0] - 1.0 / n).abs() < 1e-12);
        assert!((grad[cd.dim() - 1] - 1.0).abs() < 1e-12);
        for (i, v) in y[1..cd.dim() - 1].iter_mut().enumerate() {
            *v = if i % 2 == 0 { 1e6 } else { -1e6 };
        }
        assert!(cd.log_density_grad(&y, &mut grad, &mut scratch).is_finite());
        assert!(grad.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn curved_simplex_matches_stan_237_ilr_and_bridgestan_and_handles_extremes() {
    type SimplexRef<'a> = (&'a str, &'a [f64], &'a [f64], &'a [f64], f64, &'a [f64]);
    // Exact stanc 2.39 --debug-mir for:
    //   data { int<lower=2> K; vector[K] weights; vector<lower=0>[K] alpha; }
    //   parameters { simplex[K] phi; }
    //   model { phi ~ dirichlet(alpha); target += dot_product(weights, phi); }
    let simplex_mir = r"
((functions_block ())
 (input_vars
  ((K <opaque> SInt)
   (weights <opaque> (SVector AoS (Var K)))
   (alpha <opaque> (SVector AoS (Var K)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id weights) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id alpha) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id phi) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
   (TargetPE (FunApp (StanLib dirichlet_lpdf (FnLpdf true) AoS) ((Var phi) (Var alpha))))
   (TargetPE (FunApp (StanLib dot_product FnPlain AoS) ((Var weights) (Var phi))))))
 (output_vars
  ((phi <opaque>
    ((out_unconstrained_st (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))))
     (out_constrained_st (SVector AoS (Var K)))
     (out_block Parameters) (out_trans Simplex))))))
";

    // 1. Exact BridgeStan 2.9.0 (Stan 2.39.0) reference points for K = 2, 3, 8 (both pure
    //    Jacobian with alpha = 1, weights = 0 and general Dirichlet + linear functional).
    let bridgestan_cases: &[SimplexRef<'_>] = &[
        (
            "k2_jacobian_only",
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[0.75],
            -1.308_698_557_012_650_8,
            &[-0.686_789_297_553_444_1],
        ),
        (
            "k2_dirichlet_weighted",
            &[0.5, 2.0],
            &[0.35, -1.1],
            &[0.75],
            -2.540_927_529_749_543,
            &[-1.527_398_205_129_366_6],
        ),
        (
            "k3_jacobian_only",
            &[1.0, 1.0, 1.0],
            &[0.0, 0.0, 0.0],
            &[-1.2, 0.35],
            -3.564_441_430_216_574_3,
            &[1.185_087_359_843_335_4, -0.524_046_769_244_596_4],
        ),
        (
            "k3_dirichlet_weighted",
            &[0.5, 2.0, 1.4],
            &[0.35, -1.1, 0.24],
            &[-1.2, 0.35],
            -4.231_380_723_736_023,
            &[0.781_173_852_278_710_2, -1.014_584_958_921_691_8],
        ),
        (
            "k8_jacobian_only",
            &[1.0; 8],
            &[0.0; 8],
            &[0.25, -0.4, 1.3, -1.7, 0.1, 0.7, -0.85],
            -18.556_509_849_717_525,
            &[
                -0.148_577_556_671_199_98,
                0.297_597_806_113_711_6,
                -0.490_891_524_984_619_24,
                2.343_073_893_240_695_6,
                -0.435_702_629_833_029_04,
                -0.650_095_717_100_008,
                0.566_180_352_121_518,
            ],
        ),
        (
            "k8_dirichlet_weighted",
            &[0.5, 2.0, 1.4, 0.75, 1.0, 2.25, 0.25, 1.75],
            &[0.35, -1.1, 0.24, 1.75, 2.1, -0.4, 0.92, -0.1],
            &[0.25, -0.4, 1.3, -1.7, 0.1, 0.7, -0.85],
            -21.147_698_132_678_833,
            &[
                -1.190_356_813_477_474,
                0.238_659_933_123_472_33,
                -0.215_247_526_446_822_3,
                2.548_937_091_809_580_4,
                -1.421_359_549_805_612_6,
                0.208_191_012_058_127_84,
                0.347_401_242_304_928_3,
            ],
        ),
    ];

    let mut sc = DensityScratch::default();
    for &(label, alpha, weights, y, bs_lp, bs_grad) in bridgestan_cases {
        let data = serde_json::json!({
            "K": alpha.len(),
            "alpha": alpha,
            "weights": weights,
        })
        .to_string();
        let cd = compile(simplex_mir, &data);
        assert_eq!(cd.dim(), alpha.len() - 1);
        let mut grad = vec![0.0; cd.dim()];
        let lp = cd.log_density_grad(y, &mut grad, &mut sc);

        // Exact (no offset!) parity with BridgeStan 2.9 / Stan 2.39 and analytical formula.
        let (ref_lp, ref_grad) = ref_simplex_dirichlet_weighted(y, alpha, weights);
        assert!(
            (lp - bs_lp).abs() <= 1e-12 * (1.0 + bs_lp.abs()),
            "{label}: lp={lp} vs bridgestan={bs_lp}"
        );
        assert!(
            (lp - ref_lp).abs() <= 1e-12 * (1.0 + ref_lp.abs()),
            "{label}: lp={lp} vs ref={ref_lp}"
        );
        let top = bs_grad.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
        for (i, ((&g, &bg), &rg)) in grad.iter().zip(bs_grad).zip(&ref_grad).enumerate() {
            assert!(
                (g - bg).abs() <= 1e-12 * top,
                "{label}: grad[{i}]={g} vs bridgestan={bg}"
            );
            assert!(
                (g - rg).abs() <= 1e-12 * top,
                "{label}: grad[{i}]={g} vs ref={rg}"
            );
        }
        // The schema still uses Stan's pre-2.37 stick-breaking coordinates.
        // Compare at the same constrained point. The ILR log-Jacobian differs
        // by log(sqrt(K)) from the triangular stick-breaking determinant.
        if label.ends_with("jacobian_only") {
            use numenomics_ir::{SupportConstraint, VarType};
            let legacy = VarType::Constrained(SupportConstraint::Simplex);
            let (phi, _, _) = ref_simplex(y);
            let mut stick = vec![0.0; y.len()];
            legacy.unconstrain(&phi, &mut stick).unwrap();
            let mut recovered = vec![0.0; phi.len()];
            let jac = legacy.constrain(&stick, &mut recovered);
            for (p, q) in phi.iter().zip(recovered) {
                assert!(((p - q) / p).abs() < 1e-12);
            }
            assert!((lp - jac - 0.5 * (phi.len() as f64).ln()).abs() < 1e-12);
        }
        check_fd(&cd, y, 1e-6, 1e-6, label);
    }

    // 2. Higher-D (K = 16) + extreme unconstrained inputs (±50, ±500, ±1000, ±1e6)
    //    where exp(log_phi) underflows to 0.0: must remain finite with exact analytical parity.
    for k in [2usize, 3, 5, 16] {
        let alpha: Vec<f64> = (0..k).map(|i| 0.35 + 0.25 * (i % 5) as f64).collect();
        let weights: Vec<f64> = (0..k).map(|i| ((i + 1) as f64 * 0.7).sin()).collect();
        let data = serde_json::json!({
            "K": k,
            "alpha": alpha,
            "weights": weights,
        })
        .to_string();
        let cd = compile(simplex_mir, &data);

        for scale in [0.0, 1.0, 50.0, 500.0, 1000.0, 1e6] {
            let y: Vec<f64> = (0..k - 1)
                .map(|i| scale * if i % 2 == 0 { 1.0 } else { -1.0 } * (1.0 + 0.1 * i as f64))
                .collect();
            let mut grad = vec![0.0; k - 1];
            let lp = cd.log_density_grad(&y, &mut grad, &mut sc);
            let (ref_lp, ref_grad) = ref_simplex_dirichlet_weighted(&y, &alpha, &weights);
            assert!(
                lp.is_finite(),
                "k={k} scale={scale}: non-finite lp={lp} at y={y:?}"
            );
            assert!(
                grad.iter().all(|g| g.is_finite()),
                "k={k} scale={scale}: non-finite grad={grad:?}"
            );
            assert!(
                (lp - ref_lp).abs() <= 1e-12 * (1.0 + ref_lp.abs()),
                "k={k} scale={scale}: lp={lp} vs ref={ref_lp}"
            );
            let top = ref_grad.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
            for (i, (&g, &rg)) in grad.iter().zip(&ref_grad).enumerate() {
                assert!(
                    (g - rg).abs() <= 1e-12 * top,
                    "k={k} scale={scale}: grad[{i}]={g} vs ref={rg}"
                );
            }
        }
    }
}

#[test]
fn dirichlet_prior_and_r2d2m2_match_exact_and_reject_invalid() {
    // 1. r2d2m2_multilevel structure: simplex[M] phi ~ dirichlet(dir_alpha), R2 ~ beta,
    //    W = R2 / (1 - R2), lambda = sigma * sqrt(W * phi), normal likelihood.
    let r2d2_mir = r"
((functions_block ())
 (input_vars
  ((N <opaque> SInt) (K <opaque> SInt) (J1 <opaque> SInt) (J2 <opaque> SInt) (M <opaque> SInt)
   (X <opaque> (SMatrix AoS (Var N) (Var K)))
   (g1 <opaque> (SArray SInt (Var N)))
   (g2 <opaque> (SArray SInt (Var N)))
   (y <opaque> (SVector AoS (Var N)))
   (r2_a <opaque> SReal)
   (r2_b <opaque> SReal)
   (dir_alpha <opaque> (SVector AoS (Var M)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id J1) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id J2) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id M) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id X) (decl_type (Sized (SMatrix AoS (Var N) (Var K)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id g1) (decl_type (Sized (SArray SInt (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id g2) (decl_type (Sized (SArray SInt (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id r2_a) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id r2_b) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id dir_alpha) (decl_type (Sized (SVector AoS (Var M)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id intercept) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id sigma) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id R2) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id phi) (decl_type (Sized (SVector AoS (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id z_beta) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id z_g1) (decl_type (Sized (SVector AoS (Var J1)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id z_g2) (decl_type (Sized (SVector AoS (Var J2)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id W) (decl_type (Sized SReal))
    (initialize (Assign (FunApp (StanLib Divide__ FnPlain AoS) ((Var R2) (FunApp (StanLib Minus__ FnPlain AoS) ((Lit Real 1.0) (Var R2))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id lambda) (decl_type (Sized (SVector AoS (Var M))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Var sigma) (FunApp (StanLib sqrt FnPlain AoS) ((FunApp (StanLib Times__ FnPlain AoS) ((Var W) (Var phi))))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id beta) (decl_type (Sized (SVector AoS (Var K))))
    (initialize (Assign (FunApp (StanLib EltTimes__ FnPlain AoS) ((Indexed (Var lambda) ((Between (Lit Int 1) (Var K)))) (Var z_beta))))))
   (Decl (decl_adtype AutoDiffable) (decl_id u1) (decl_type (Sized (SVector AoS (Var J1))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Indexed (Var lambda) ((Single (FunApp (StanLib Plus__ FnPlain AoS) ((Var K) (Lit Int 1)))))) (Var z_g1))))))
   (Decl (decl_adtype AutoDiffable) (decl_id u2) (decl_type (Sized (SVector AoS (Var J2))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Indexed (Var lambda) ((Single (FunApp (StanLib Plus__ FnPlain AoS) ((Var K) (Lit Int 2)))))) (Var z_g2))))))
   (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS) ((Var intercept) (Lit Real 0.0) (Lit Real 2.0))))
   (TargetPE (FunApp (StanLib exponential_lupdf (FnLpdf true) AoS) ((Var sigma) (Lit Real 1.0))))
   (TargetPE (FunApp (StanLib beta_lupdf (FnLpdf true) AoS) ((Var R2) (Var r2_a) (Var r2_b))))
   (TargetPE (FunApp (StanLib dirichlet_lupdf (FnLpdf true) AoS) ((Var phi) (Var dir_alpha))))
   (TargetPE (FunApp (StanLib std_normal_lupdf (FnLpdf true) AoS) ((Var z_beta))))
   (TargetPE (FunApp (StanLib std_normal_lupdf (FnLpdf true) AoS) ((Var z_g1))))
   (TargetPE (FunApp (StanLib std_normal_lupdf (FnLpdf true) AoS) ((Var z_g2))))
   (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS)
    ((Var y)
     (FunApp (StanLib Plus__ FnPlain AoS)
      ((FunApp (StanLib Plus__ FnPlain AoS)
        ((FunApp (StanLib Plus__ FnPlain AoS)
          ((Var intercept) (FunApp (StanLib Times__ FnPlain AoS) ((Var X) (Var beta)))))
         (Indexed (Var u1) ((MultiIndex (Var g1))))))
       (Indexed (Var u2) ((MultiIndex (Var g2))))))
     (Var sigma))))))
 (output_vars
  ((intercept <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity)))
   (sigma <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
   (R2 <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans (LowerUpper (Lit Real 0.0) (Lit Real 1.0)))))
   (phi <opaque> ((out_constrained_st (SVector AoS (Var M))) (out_unconstrained_st (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var M) (Lit Int 1))))) (out_block Parameters) (out_trans Simplex)))
   (z_beta <opaque> ((out_constrained_st (SVector AoS (Var K))) (out_unconstrained_st (SVector AoS (Var K))) (out_block Parameters) (out_trans Identity)))
   (z_g1 <opaque> ((out_constrained_st (SVector AoS (Var J1))) (out_unconstrained_st (SVector AoS (Var J1))) (out_block Parameters) (out_trans Identity)))
   (z_g2 <opaque> ((out_constrained_st (SVector AoS (Var J2))) (out_unconstrained_st (SVector AoS (Var J2))) (out_block Parameters) (out_trans Identity))))))
";
    let (n, k, j1, j2) = (10usize, 3usize, 3usize, 2usize);
    let m = k + 2;
    let x_mat: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..k)
                .map(|c| 0.5 * ((i * 3 + c * 7 + 1) as f64).sin())
                .collect()
        })
        .collect();
    let g1: Vec<usize> = (0..n).map(|i| (i % j1) + 1).collect();
    let g2: Vec<usize> = (0..n).map(|i| (i % j2) + 1).collect();
    let y_vec: Vec<f64> = (0..n).map(|i| 0.6 * (i as f64 + 0.5).cos()).collect();
    let (r2_a, r2_b) = (1.5_f64, 2.5_f64);
    let dir_alpha = [0.5, 0.75, 1.0, 1.5, 2.0];
    let data = serde_json::json!({
        "N": n, "K": k, "J1": j1, "J2": j2, "M": m,
        "X": x_mat, "g1": g1, "g2": g2, "y": y_vec,
        "r2_a": r2_a, "r2_b": r2_b, "dir_alpha": dir_alpha,
    })
    .to_string();
    let cd = compile(r2d2_mir, &data);
    // dim = 1 + 1 + 1 + (M-1) + K + J1 + J2 = 3 + 4 + 3 + 3 + 2 = 15
    assert_eq!(cd.dim(), 15);
    let theta: Vec<f64> = (0..cd.dim())
        .map(|i| 0.2 * ((i + 1) as f64 * 0.6).sin())
        .collect();
    check_fd(&cd, &theta, 1e-6, 1e-6, "r2d2m2_multilevel");

    // Exact analytical log-density check (up to data-only normalizers dropped by propto).
    let eval_analytical = |th: &[f64]| -> f64 {
        let intercept = th[0];
        let log_sigma = th[1];
        let sigma = log_sigma.exp();
        let logit_r2 = th[2];
        let r2 = 1.0 / (1.0 + (-logit_r2).exp());
        let (phi, log_phi, simplex_jac) = ref_simplex(&th[3..3 + m - 1]);
        let z_beta = &th[3 + m - 1..3 + m - 1 + k];
        let z_g1 = &th[3 + m - 1 + k..3 + m - 1 + k + j1];
        let z_g2 = &th[3 + m - 1 + k + j1..];
        let w = r2 / (1.0 - r2);
        let lambda: Vec<f64> = phi.iter().map(|&p| sigma * (w * p).sqrt()).collect();
        let beta: Vec<f64> = (0..k).map(|c| lambda[c] * z_beta[c]).collect();

        let mut lp = 0.0;
        // Jacobians: lower(0) -> log_sigma; bounded(0,1) -> ln(r2) + ln(1-r2); simplex -> simplex_jac
        lp += log_sigma + r2.ln() + (1.0 - r2).ln() + simplex_jac;
        // intercept ~ normal(0, 2)
        lp += -0.5 * (intercept / 2.0).powi(2) - 2.0_f64.ln() - HALF_LN_2PI;
        // sigma ~ exponential(1)
        lp += -sigma;
        // R2 ~ beta(r2_a, r2_b)
        lp += (r2_a - 1.0) * r2.ln() + (r2_b - 1.0) * (1.0 - r2).ln() + lgamma(r2_a + r2_b)
            - lgamma(r2_a)
            - lgamma(r2_b);
        // phi ~ dirichlet(dir_alpha) (propto drops normalizer)
        lp += dir_alpha
            .iter()
            .zip(&log_phi)
            .map(|(&a, &l)| (a - 1.0) * l)
            .sum::<f64>();
        // std_normal priors
        for &z in z_beta.iter().chain(z_g1).chain(z_g2) {
            lp += -0.5 * z * z - HALF_LN_2PI;
        }
        // y ~ normal(mu, sigma)
        for i in 0..n {
            let xb: f64 = (0..k).map(|c| x_mat[i][c] * beta[c]).sum();
            let mu = intercept + xb + lambda[k] * z_g1[g1[i] - 1] + lambda[k + 1] * z_g2[g2[i] - 1];
            lp += -0.5 * ((y_vec[i] - mu) / sigma).powi(2) - log_sigma - HALF_LN_2PI;
        }
        lp
    };

    let mut sc = DensityScratch::default();
    let theta2: Vec<f64> = theta.iter().map(|&v| v * 1.4 - 0.15).collect();
    let (got1, ref1) = (cd.log_density(&theta, &mut sc), eval_analytical(&theta));
    let (got2, ref2) = (cd.log_density(&theta2, &mut sc), eval_analytical(&theta2));
    // Difference between two points must match to < 1e-12 (any constant normalizer cancels).
    let delta_got = got2 - got1;
    let delta_ref = ref2 - ref1;
    assert!(
        (delta_got - delta_ref).abs() <= 1e-12 * (1.0 + delta_ref.abs()),
        "r2d2m2 delta lp mismatch: {delta_got} vs {delta_ref}"
    );

    // 2. Error / safe-rejection paths for dirichlet:
    //    (a) non-positive alpha, (b) length mismatch, (c) parameter-dependent alpha,
    //    (d) non-parameter simplex vector.
    let dir_data_mir = r"
((functions_block ())
 (input_vars ((K <opaque> SInt) (alpha <opaque> (SVector AoS (Var K)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id alpha) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id phi) (decl_type (Sized (SVector AoS (Lit Int 3)))) (initialize Default))
   (TargetPE (FunApp (StanLib dirichlet_lupdf (FnLpdf true) AoS) ((Var phi) (Var alpha))))))
 (output_vars
  ((phi <opaque> ((out_constrained_st (SVector AoS (Lit Int 3))) (out_unconstrained_st (SVector AoS (Lit Int 2))) (out_block Parameters) (out_trans Simplex))))))
";
    // Non-positive concentration -> Err
    let bad_neg =
        ModelGraph::from_stan_mir(dir_data_mir, None, r#"{"K": 3, "alpha": [1.0, 0.0, 1.0]}"#)
            .unwrap()
            .compile_density();
    assert!(bad_neg.is_err(), "expected error for alpha=0.0");

    // Length mismatch -> Err
    let bad_len = ModelGraph::from_stan_mir(dir_data_mir, None, r#"{"K": 2, "alpha": [1.0, 2.0]}"#)
        .unwrap()
        .compile_density();
    assert!(bad_len.is_err(), "expected error for mismatched alpha len");

    // Parameter-dependent alpha -> Err (safe fallback, does not drop parameter-dependent normalizer)
    let param_alpha_mir = r"
((functions_block ())
 (input_vars ())
 (prepare_data ())
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id phi) (decl_type (Sized (SVector AoS (Lit Int 3)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id alpha) (decl_type (Sized (SVector AoS (Lit Int 3)))) (initialize Default))
   (TargetPE (FunApp (StanLib dirichlet_lupdf (FnLpdf true) AoS) ((Var phi) (Var alpha))))))
 (output_vars
  ((phi <opaque> ((out_constrained_st (SVector AoS (Lit Int 3))) (out_unconstrained_st (SVector AoS (Lit Int 2))) (out_block Parameters) (out_trans Simplex)))
   (alpha <opaque> ((out_constrained_st (SVector AoS (Lit Int 3))) (out_unconstrained_st (SVector AoS (Lit Int 3))) (out_block Parameters) (out_trans (Lower (Lit Real 0.0))))))))
";
    let bad_param_alpha = ModelGraph::from_stan_mir(param_alpha_mir, None, "{}")
        .unwrap()
        .compile_density();
    assert!(
        bad_param_alpha.is_err(),
        "expected safe fallback for parameter-dependent dirichlet alpha"
    );

    // Non-parameter simplex -> Err (safe fallback, does not skip Stan's check_simplex)
    let non_simplex_mir = r"
((functions_block ())
 (input_vars ((alpha <opaque> (SVector AoS (Lit Int 3)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id alpha) (decl_type (Sized (SVector AoS (Lit Int 3)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id v) (decl_type (Sized (SVector AoS (Lit Int 3)))) (initialize Default))
   (TargetPE (FunApp (StanLib dirichlet_lupdf (FnLpdf true) AoS) ((Var v) (Var alpha))))))
 (output_vars
  ((v <opaque> ((out_constrained_st (SVector AoS (Lit Int 3))) (out_unconstrained_st (SVector AoS (Lit Int 3))) (out_block Parameters) (out_trans Identity))))))
";
    let bad_non_simplex =
        ModelGraph::from_stan_mir(non_simplex_mir, None, r#"{"alpha": [1.0, 2.0, 3.0]}"#)
            .unwrap()
            .compile_density();
    assert!(
        bad_non_simplex.is_err(),
        "expected safe fallback for dirichlet on non-parameter simplex"
    );
}

#[test]
fn compiled_density_categorical_and_multinomial_match_factor_graph_and_fd() {
    use numenomics_ir::graph::Expr;
    use numenomics_ir::{FactorGraph, FactorKind, VarType};

    // CategoricalLogit + MultinomialLogit over unconstrained logits, plus Categorical + Multinomial
    // over a simplex parameter compiled through ModelGraph / CompiledDensity.
    let mut g = FactorGraph::new();
    let eta = g
        .add_block("eta", VarType::Continuous, &[4], false)
        .unwrap();
    let args: Vec<Expr> = (0..4).map(|j| g.var(eta, j)).collect();
    g.add_factor(
        "cat_logit",
        FactorKind::CategoricalLogit { k: 3, n_cat: 4 },
        &args,
    )
    .unwrap();
    g.add_factor(
        "mult_logit",
        FactorKind::MultinomialLogit {
            counts: vec![2, 0, 5, 1],
        },
        &args,
    )
    .unwrap();
    let cd = CompiledDensity::compile(&g).expect("categorical/multinomial_logit compile");
    let theta = [0.4, -0.8, 1.1, -0.2];
    let mut want_grad = vec![0.0; 4];
    let want_lp = g.eval_log_density_grad(&theta, &mut want_grad).unwrap();
    let mut got_grad = vec![0.0; 4];
    let mut sc = DensityScratch::default();
    let got_lp = cd.log_density_grad(&theta, &mut got_grad, &mut sc);
    assert!(
        (got_lp - want_lp).abs() <= 1e-13 * (1.0 + want_lp.abs()),
        "lp mismatch: {got_lp} vs {want_lp}"
    );
    for (i, (&a, &b)) in got_grad.iter().zip(&want_grad).enumerate() {
        assert!(
            (a - b).abs() <= 1e-13 * (1.0 + b.abs()),
            "grad[{i}] mismatch: {a} vs {b}"
        );
    }
    check_fd(&cd, &theta, 1e-6, 1e-6, "categorical_multinomial_logit");

    // Categorical + Multinomial on a simplex parameter via Stan MIR.
    let prob_mir = r"
((functions_block ())
 (input_vars
  ((y_cat <opaque> (SArray SInt (Lit Int 4)))
   (y_mul <opaque> (SArray SInt (Lit Int 3)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id y_cat) (decl_type (Sized (SArray SInt (Lit Int 4)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id y_mul) (decl_type (Sized (SArray SInt (Lit Int 3)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id phi) (decl_type (Sized (SVector AoS (Lit Int 3)))) (initialize Default))
   (TargetPE (FunApp (StanLib categorical_lupmf (FnLpdf true) AoS) ((Var y_cat) (Var phi))))
   (TargetPE (FunApp (StanLib multinomial_lupmf (FnLpdf true) AoS) ((Var y_mul) (Var phi))))))
 (output_vars
  ((phi <opaque> ((out_constrained_st (SVector AoS (Lit Int 3))) (out_unconstrained_st (SVector AoS (Lit Int 2))) (out_block Parameters) (out_trans Simplex))))))
";
    let pcd = compile(prob_mir, r#"{"y_cat": [1, 2, 3, 2], "y_mul": [2, 0, 3]}"#);
    check_fd(
        &pcd,
        &[0.35, -0.7],
        1e-6,
        1e-6,
        "categorical_multinomial_simplex",
    );
}

/// Analytical Stan `cholesky_factor_corr[n]` constrain transform (`y -> (L, log|J|)`).
fn ref_cholesky_corr(n: usize, y: &[f64]) -> (Vec<f64>, f64) {
    assert_eq!(y.len(), n * n.saturating_sub(1) / 2);
    let mut lower = vec![0.0; n * n];
    let mut idx = 0usize;
    let mut log_jac = 0.0;
    for i in 0..n {
        let mut half_log_scale = 0.0_f64;
        for j in 0..i {
            let z = y[idx].tanh();
            idx += 1;
            let half_l = 0.5 * (1.0 - z * z).ln();
            lower[i + n * j] = z * half_log_scale.exp();
            log_jac += (i - j + 1) as f64 * half_l;
            half_log_scale += half_l;
        }
        lower[i + n * i] = half_log_scale.exp();
    }
    (lower, log_jac)
}

#[test]
fn stage0_structural_discovery_r2d2m2_51_to_9_and_exact_graph_parity() {
    use numenomics_ir::planner::{PlannerConfig, compile as plan_compile};
    use numenomics_ir::{FactorKind, LiftLevel, lift_stan_mir};

    // r2d2m2_multilevel: dim = 1 (intercept) + 1 (sigma) + 1 (R2) + (M-1)=7 (phi)
    //                        + K=6 (z_beta) + J1=20 (z_g1) + J2=15 (z_g2) = 51.
    // Stage-0 discovers exact Gaussian block (intercept, z_beta, z_g1, z_g2 = 42 coords),
    // retaining (sigma, R2, phi = 9 coords) -> 51 -> 9.
    let r2d2_mir = r"
((functions_block ())
 (input_vars
  ((N <opaque> SInt) (K <opaque> SInt) (J1 <opaque> SInt) (J2 <opaque> SInt) (M <opaque> SInt)
   (X <opaque> (SMatrix AoS (Var N) (Var K)))
   (g1 <opaque> (SArray SInt (Var N)))
   (g2 <opaque> (SArray SInt (Var N)))
   (y <opaque> (SVector AoS (Var N)))
   (r2_a <opaque> SReal)
   (r2_b <opaque> SReal)
   (dir_alpha <opaque> (SVector AoS (Var M)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id J1) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id J2) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id M) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id X) (decl_type (Sized (SMatrix AoS (Var N) (Var K)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id g1) (decl_type (Sized (SArray SInt (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id g2) (decl_type (Sized (SArray SInt (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SVector AoS (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id r2_a) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id r2_b) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id dir_alpha) (decl_type (Sized (SVector AoS (Var M)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id intercept) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id sigma) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id R2) (decl_type (Sized SReal)) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id phi) (decl_type (Sized (SVector AoS (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id z_beta) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id z_g1) (decl_type (Sized (SVector AoS (Var J1)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id z_g2) (decl_type (Sized (SVector AoS (Var J2)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id W) (decl_type (Sized SReal))
    (initialize (Assign (FunApp (StanLib Divide__ FnPlain AoS) ((Var R2) (FunApp (StanLib Minus__ FnPlain AoS) ((Lit Real 1.0) (Var R2))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id lambda) (decl_type (Sized (SVector AoS (Var M))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Var sigma) (FunApp (StanLib sqrt FnPlain AoS) ((FunApp (StanLib Times__ FnPlain AoS) ((Var W) (Var phi))))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id beta) (decl_type (Sized (SVector AoS (Var K))))
    (initialize (Assign (FunApp (StanLib EltTimes__ FnPlain AoS) ((Indexed (Var lambda) ((Between (Lit Int 1) (Var K)))) (Var z_beta))))))
   (Decl (decl_adtype AutoDiffable) (decl_id u1) (decl_type (Sized (SVector AoS (Var J1))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Indexed (Var lambda) ((Single (FunApp (StanLib Plus__ FnPlain AoS) ((Var K) (Lit Int 1)))))) (Var z_g1))))))
   (Decl (decl_adtype AutoDiffable) (decl_id u2) (decl_type (Sized (SVector AoS (Var J2))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Indexed (Var lambda) ((Single (FunApp (StanLib Plus__ FnPlain AoS) ((Var K) (Lit Int 2)))))) (Var z_g2))))))
   (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS) ((Var intercept) (Lit Real 0.0) (Lit Real 2.0))))
   (TargetPE (FunApp (StanLib exponential_lupdf (FnLpdf true) AoS) ((Var sigma) (Lit Real 1.0))))
   (TargetPE (FunApp (StanLib beta_lupdf (FnLpdf true) AoS) ((Var R2) (Var r2_a) (Var r2_b))))
   (TargetPE (FunApp (StanLib dirichlet_lupdf (FnLpdf true) AoS) ((Var phi) (Var dir_alpha))))
   (TargetPE (FunApp (StanLib std_normal_lupdf (FnLpdf true) AoS) ((Var z_beta))))
   (TargetPE (FunApp (StanLib std_normal_lupdf (FnLpdf true) AoS) ((Var z_g1))))
   (TargetPE (FunApp (StanLib std_normal_lupdf (FnLpdf true) AoS) ((Var z_g2))))
   (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS)
    ((Var y)
     (FunApp (StanLib Plus__ FnPlain AoS)
      ((FunApp (StanLib Plus__ FnPlain AoS)
        ((FunApp (StanLib Plus__ FnPlain AoS)
          ((Var intercept) (FunApp (StanLib Times__ FnPlain AoS) ((Var X) (Var beta)))))
         (Indexed (Var u1) ((MultiIndex (Var g1))))))
       (Indexed (Var u2) ((MultiIndex (Var g2))))))
     (Var sigma))))))
 (output_vars
  ((intercept <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans Identity)))
   (sigma <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
   (R2 <opaque> ((out_constrained_st SReal) (out_unconstrained_st SReal) (out_block Parameters) (out_trans (LowerUpper (Lit Real 0.0) (Lit Real 1.0)))))
   (phi <opaque> ((out_constrained_st (SVector AoS (Var M))) (out_unconstrained_st (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var M) (Lit Int 1))))) (out_block Parameters) (out_trans Simplex)))
   (z_beta <opaque> ((out_constrained_st (SVector AoS (Var K))) (out_unconstrained_st (SVector AoS (Var K))) (out_block Parameters) (out_trans Identity)))
   (z_g1 <opaque> ((out_constrained_st (SVector AoS (Var J1))) (out_unconstrained_st (SVector AoS (Var J1))) (out_block Parameters) (out_trans Identity)))
   (z_g2 <opaque> ((out_constrained_st (SVector AoS (Var J2))) (out_unconstrained_st (SVector AoS (Var J2))) (out_block Parameters) (out_trans Identity))))))
";
    let (n, k, j1, j2) = (40usize, 6usize, 20usize, 15usize);
    let m = k + 2;
    let x_mat: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..k)
                .map(|c| 0.4 * ((i * 3 + c * 7 + 1) as f64).sin())
                .collect()
        })
        .collect();
    let g1: Vec<usize> = (0..n).map(|i| (i % j1) + 1).collect();
    let g2: Vec<usize> = (0..n).map(|i| (i % j2) + 1).collect();
    let y_vec: Vec<f64> = (0..n).map(|i| 0.5 * (i as f64 + 0.3).cos()).collect();
    let dir_alpha: Vec<f64> = (0..m).map(|c| 0.5 + 0.25 * c as f64).collect();
    let data = serde_json::json!({
        "N": n, "K": k, "J1": j1, "J2": j2, "M": m,
        "X": x_mat, "g1": g1, "g2": g2, "y": y_vec,
        "r2_a": 1.5, "r2_b": 2.5, "dir_alpha": dir_alpha,
    })
    .to_string();

    // Check WHITELIST via --info JSON report.
    let info = r#"{"distributions": ["normal_lupdf", "exponential_lupdf", "beta_lupdf", "dirichlet_lupdf", "std_normal_lupdf"]}"#;
    let lifted = lift_stan_mir(r2d2_mir, Some(info), &data).unwrap();
    assert_eq!(lifted.report.level, LiftLevel::L2);
    assert!(
        lifted.report.unsupported_distributions.is_empty(),
        "unexpected unsupported dists: {:?}",
        lifted.report.unsupported_distributions
    );

    let mg = ModelGraph::from_stan_mir(r2d2_mir, Some(info), &data).unwrap();
    assert_eq!(mg.lift_level, LiftLevel::L2);
    assert!(!mg.graph.has_opaque());
    assert_eq!(mg.dim, 51);

    // Stage-0 Gaussian block discovery: 51 -> 9 (42 eliminated).
    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let plan = plan_compile(&mg.graph, &pcfg).unwrap();
    let red = plan.reduced();
    assert_eq!(red.dim(), 9, "r2d2m2 should reduce 51 -> 9");
    let elim_total: usize = red
        .factors()
        .iter()
        .filter_map(|f| match &f.kind {
            FactorKind::GaussianMarginal(spec) => Some(spec.dim),
            _ => None,
        })
        .sum();
    assert_eq!(elim_total, 42);

    // Exact density & gradient parity (< 1e-12) between FactorGraph and CompiledDensity.
    let cd = mg.compile_density().unwrap();
    let theta: Vec<f64> = (0..51)
        .map(|i| 0.15 * (f64::from(i + 1) * 0.73).sin())
        .collect();
    let mut grad_g = vec![0.0; 51];
    let lp_g = mg.graph.eval_log_density_grad(&theta, &mut grad_g).unwrap();
    let mut grad_c = vec![0.0; 51];
    let mut sc = DensityScratch::default();
    let lp_c = cd.log_density_grad(&theta, &mut grad_c, &mut sc);
    assert!(
        (lp_g - lp_c).abs() <= 1e-12 * (1.0 + lp_c.abs()),
        "r2d2m2 lp mismatch: graph={lp_g} vs compiled={lp_c}"
    );
    let g_scale = grad_c.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
    for (i, (&a, &b)) in grad_g.iter().zip(&grad_c).enumerate() {
        assert!(
            (a - b).abs() <= 1e-12 * g_scale,
            "r2d2m2 grad[{i}] mismatch: graph={a} vs compiled={b}"
        );
    }

    // Reduced marginal graph evaluates cleanly and matches central finite differences.
    let red_th: Vec<f64> = (0..9).map(|i| 0.12 * f64::from(i + 1).cos()).collect();
    let mut red_grad = vec![0.0; 9];
    let red_lp = red.eval_log_density_grad(&red_th, &mut red_grad).unwrap();
    assert!(red_lp.is_finite());
    assert!(red_grad.iter().all(|g| g.is_finite()));
    let h_fd = 1e-6_f64;
    let mut red_x = red_th.clone();
    let mut red_fd = vec![0.0; 9];
    for i in 0..9 {
        let base = red_th[i];
        red_x[i] = base + h_fd;
        let fp = red.eval_log_density(&red_x).unwrap();
        red_x[i] = base - h_fd;
        let fm = red.eval_log_density(&red_x).unwrap();
        red_x[i] = base;
        red_fd[i] = (fp - fm) / (2.0 * h_fd);
    }
    let red_scale = red_fd.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    for (i, (&g, &w)) in red_grad.iter().zip(&red_fd).enumerate() {
        assert!(
            (g - w).abs() <= 1e-5 * red_scale,
            "r2d2m2 reduced grad[{i}] mismatch: got={g} vs fd={w}"
        );
    }
}

#[test]
fn stage0_structural_discovery_mv_regression_lkj_99_to_12_and_exact_parity() {
    use numenomics_ir::planner::{PlannerConfig, compile as plan_compile};
    use numenomics_ir::{FactorKind, LiftLevel, lift_stan_mir};

    // mv_regression_lkj: M=3, K=4, J=24
    // Retained: tau_u(3) + L_u(3) + sigma_y(3) + L_y(3) = 12
    // Eliminated: alpha(3) + beta(4*3=12) + z_u(24*3=72) = 87
    // Total dim = 99 -> 12.
    let mv_lkj_mir = r"
((functions_block ())
 (input_vars
  ((N <opaque> SInt) (J <opaque> SInt) (K <opaque> SInt) (M <opaque> SInt)
   (X <opaque> (SMatrix AoS (Var N) (Var K)))
   (group <opaque> (SArray SInt (Var N)))
   (Y <opaque> (SArray (SVector AoS (Var M)) (Var N)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id N) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id J) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id M) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id X) (decl_type (Sized (SMatrix AoS (Var N) (Var K)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id group) (decl_type (Sized (SArray SInt (Var N)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id Y) (decl_type (Sized (SArray (SVector AoS (Var M)) (Var N)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id alpha) (decl_type (Sized (SVector AoS (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id beta) (decl_type (Sized (SArray (SVector AoS (Var M)) (Var K)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id tau_u) (decl_type (Sized (SVector AoS (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id L_u) (decl_type (Sized (SMatrix AoS (Var M) (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id z_u) (decl_type (Sized (SArray (SVector AoS (Var M)) (Var J)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id sigma_y) (decl_type (Sized (SVector AoS (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id L_y) (decl_type (Sized (SMatrix AoS (Var M) (Var M)))) (initialize Default))
   (Decl (decl_adtype AutoDiffable) (decl_id L_cov_u) (decl_type (Sized (SMatrix AoS (Var M) (Var M))))
    (initialize (Assign (FunApp (StanLib diag_pre_multiply FnPlain AoS) ((Var tau_u) (Var L_u))))))
   (Decl (decl_adtype AutoDiffable) (decl_id u) (decl_type (Sized (SArray (SVector AoS (Var M)) (Var J)))) (initialize Default))
   (For (loopvar j) (lower (Lit Int 1)) (upper (Var J))
    (body (Assignment ((LVariable u) ((Single (Var j))))
     (FunApp (StanLib Times__ FnPlain AoS) ((Var L_cov_u) (Indexed (Var z_u) ((Single (Var j)))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id L_cov_y) (decl_type (Sized (SMatrix AoS (Var M) (Var M))))
    (initialize (Assign (FunApp (StanLib diag_pre_multiply FnPlain AoS) ((Var sigma_y) (Var L_y))))))
   (Decl (decl_adtype AutoDiffable) (decl_id beta_mat) (decl_type (Sized (SMatrix AoS (Var K) (Var M)))) (initialize Default))
   (For (loopvar k) (lower (Lit Int 1)) (upper (Var K))
    (body (Assignment ((LVariable beta_mat) ((Single (Var k))))
     (FunApp (StanLib Transpose__ FnPlain AoS) ((Indexed (Var beta) ((Single (Var k)))))))))
   (Decl (decl_adtype AutoDiffable) (decl_id xb) (decl_type (Sized (SMatrix AoS (Var N) (Var M))))
    (initialize (Assign (FunApp (StanLib Times__ FnPlain AoS) ((Var X) (Var beta_mat))))))
   (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS) ((Var alpha) (Lit Real 0.0) (Lit Real 2.0))))
   (For (loopvar k) (lower (Lit Int 1)) (upper (Var K))
    (body (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS) ((Indexed (Var beta) ((Single (Var k)))) (Lit Real 0.0) (Lit Real 1.5))))))
   (TargetPE (FunApp (StanLib exponential_lupdf (FnLpdf true) AoS) ((Var tau_u) (Lit Real 1.0))))
   (TargetPE (FunApp (StanLib lkj_corr_cholesky_lupdf (FnLpdf true) AoS) ((Var L_u) (Lit Real 2.0))))
   (For (loopvar j) (lower (Lit Int 1)) (upper (Var J))
    (body (TargetPE (FunApp (StanLib std_normal_lupdf (FnLpdf true) AoS) ((Indexed (Var z_u) ((Single (Var j)))))))))
   (TargetPE (FunApp (StanLib exponential_lupdf (FnLpdf true) AoS) ((Var sigma_y) (Lit Real 1.0))))
   (TargetPE (FunApp (StanLib lkj_corr_cholesky_lupdf (FnLpdf true) AoS) ((Var L_y) (Lit Real 2.0))))
   (For (loopvar i) (lower (Lit Int 1)) (upper (Var N))
    (body (TargetPE (FunApp (StanLib multi_normal_cholesky_lupdf (FnLpdf true) AoS)
     ((Indexed (Var Y) ((Single (Var i))))
      (FunApp (StanLib Plus__ FnPlain AoS)
       ((FunApp (StanLib Plus__ FnPlain AoS)
         ((Var alpha)
          (FunApp (StanLib Transpose__ FnPlain AoS) ((Indexed (Var xb) ((Single (Var i))))))))
        (Indexed (Var u) ((Single (Indexed (Var group) ((Single (Var i)))))))))
      (Var L_cov_y))))))))
 (output_vars
  ((alpha <opaque> ((out_constrained_st (SVector AoS (Var M))) (out_unconstrained_st (SVector AoS (Var M))) (out_block Parameters) (out_trans Identity)))
   (beta <opaque> ((out_constrained_st (SArray (SVector AoS (Var M)) (Var K))) (out_unconstrained_st (SArray (SVector AoS (Var M)) (Var K))) (out_block Parameters) (out_trans Identity)))
   (tau_u <opaque> ((out_constrained_st (SVector AoS (Var M))) (out_unconstrained_st (SVector AoS (Var M))) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
   (L_u <opaque> ((out_constrained_st (SMatrix AoS (Var M) (Var M))) (out_unconstrained_st (SVector AoS (Lit Int 3))) (out_block Parameters) (out_trans CholeskyCorr)))
   (z_u <opaque> ((out_constrained_st (SArray (SVector AoS (Var M)) (Var J))) (out_unconstrained_st (SArray (SVector AoS (Var M)) (Var J))) (out_block Parameters) (out_trans Identity)))
   (sigma_y <opaque> ((out_constrained_st (SVector AoS (Var M))) (out_unconstrained_st (SVector AoS (Var M))) (out_block Parameters) (out_trans (Lower (Lit Real 0.0)))))
   (L_y <opaque> ((out_constrained_st (SMatrix AoS (Var M) (Var M))) (out_unconstrained_st (SVector AoS (Lit Int 3))) (out_block Parameters) (out_trans CholeskyCorr))))))
";
    let (n, j, k, m) = (48usize, 24usize, 4usize, 3usize);
    let x_mat: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..k)
                .map(|c| 0.35 * ((i * 3 + c * 5 + 1) as f64).sin())
                .collect()
        })
        .collect();
    let group: Vec<usize> = (0..n).map(|i| (i % j) + 1).collect();
    let y_arr: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            (0..m)
                .map(|c| 0.45 * ((i * 7 + c * 2 + 1) as f64).cos())
                .collect()
        })
        .collect();
    let data = serde_json::json!({
        "N": n, "J": j, "K": k, "M": m, "X": x_mat, "group": group, "Y": y_arr
    })
    .to_string();

    let info = r#"{"distributions": ["normal_lupdf", "exponential_lupdf", "lkj_corr_cholesky_lupdf", "std_normal_lupdf", "multi_normal_cholesky_lupdf"]}"#;
    let lifted = lift_stan_mir(mv_lkj_mir, Some(info), &data).unwrap();
    assert_eq!(lifted.report.level, LiftLevel::L2);
    assert!(
        lifted.report.unsupported_distributions.is_empty(),
        "unexpected unsupported dists: {:?}",
        lifted.report.unsupported_distributions
    );

    let mg = ModelGraph::from_stan_mir(mv_lkj_mir, Some(info), &data).unwrap();
    assert_eq!(mg.lift_level, LiftLevel::L2);
    assert!(!mg.graph.has_opaque());
    assert_eq!(mg.dim, 99);

    // Stage-0 Gaussian block discovery: 99 -> 12 (87 eliminated).
    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let plan = plan_compile(&mg.graph, &pcfg).unwrap();
    let red = plan.reduced();
    assert_eq!(red.dim(), 12, "mv_regression_lkj should reduce 99 -> 12");
    let elim_total: usize = red
        .factors()
        .iter()
        .filter_map(|f| match &f.kind {
            FactorKind::GaussianMarginal(spec) => Some(spec.dim),
            _ => None,
        })
        .sum();
    assert_eq!(elim_total, 87);

    // Exact density & gradient parity (< 1e-12) between FactorGraph and CompiledDensity,
    // plus analytical verification of CholeskyCorr + LKJ Jacobian & density.
    let cd = mg.compile_density().unwrap();
    let theta: Vec<f64> = (0..99)
        .map(|i| 0.14 * (f64::from(i + 1) * 0.67).sin())
        .collect();
    let mut grad_g = vec![0.0; 99];
    let lp_g = mg.graph.eval_log_density_grad(&theta, &mut grad_g).unwrap();
    let mut grad_c = vec![0.0; 99];
    let mut sc = DensityScratch::default();
    let lp_c = cd.log_density_grad(&theta, &mut grad_c, &mut sc);
    assert!(
        (lp_g - lp_c).abs() <= 1e-12 * (1.0 + lp_c.abs()),
        "mv_regression_lkj lp mismatch: graph={lp_g} vs compiled={lp_c}"
    );
    let g_scale = grad_c.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));
    for (i, (&a, &b)) in grad_g.iter().zip(&grad_c).enumerate() {
        assert!(
            (a - b).abs() <= 1e-12 * g_scale,
            "mv_regression_lkj grad[{i}] mismatch: graph={a} vs compiled={b}"
        );
    }

    // Standalone CholeskyCorr + LKJ analytical parity (< 1e-12) + FD check for K=4.
    let lkj_mir = r"
((functions_block ())
 (input_vars ((K <opaque> SInt) (eta <opaque> SReal)))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id eta) (decl_type (Sized SReal)) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id L) (decl_type (Sized (SMatrix AoS (Var K) (Var K)))) (initialize Default))
   (TargetPE (FunApp (StanLib lkj_corr_cholesky_lupdf (FnLpdf true) AoS) ((Var L) (Var eta))))))
 (output_vars
  ((L <opaque> ((out_constrained_st (SMatrix AoS (Var K) (Var K))) (out_unconstrained_st (SVector AoS (Lit Int 6))) (out_block Parameters) (out_trans CholeskyCorr))))))
";
    let eta = 2.5_f64;
    let lkj_mg =
        ModelGraph::from_stan_mir(lkj_mir, None, &format!(r#"{{"K": 4, "eta": {eta}}}"#)).unwrap();
    assert_eq!(lkj_mg.lift_level, LiftLevel::L2);
    assert!(!lkj_mg.graph.has_opaque());
    assert_eq!(lkj_mg.dim, 6);
    let lkj_cd = lkj_mg.compile_density().unwrap();
    let y_lkj = [0.3, -0.5, 0.7, -0.2, 0.4, -0.8];
    let (l_ref, jac_ref) = ref_cholesky_corr(4, &y_lkj);
    let lkj_lp_ref: f64 = jac_ref
        + (1..4)
            .map(|row| ((4 - 1 - row) as f64 + 2.0 * eta - 2.0) * l_ref[row + 4 * row].ln())
            .sum::<f64>();
    let mut g_lkj_graph = vec![0.0; 6];
    let lp_lkj_graph = lkj_mg
        .graph
        .eval_log_density_grad(&y_lkj, &mut g_lkj_graph)
        .unwrap();
    let mut g_lkj_cd = vec![0.0; 6];
    let lp_lkj_cd = lkj_cd.log_density_grad(&y_lkj, &mut g_lkj_cd, &mut sc);
    assert!(
        (lp_lkj_graph - lkj_lp_ref).abs() <= 1e-12 * (1.0 + lkj_lp_ref.abs()),
        "LKJ graph vs analytical mismatch: {lp_lkj_graph} vs {lkj_lp_ref}"
    );
    assert!(
        (lp_lkj_cd - lkj_lp_ref).abs() <= 1e-12 * (1.0 + lkj_lp_ref.abs()),
        "LKJ compiled vs analytical mismatch: {lp_lkj_cd} vs {lkj_lp_ref}"
    );
    for i in 0..6 {
        assert!(
            (g_lkj_graph[i] - g_lkj_cd[i]).abs() <= 1e-12 * (1.0 + g_lkj_cd[i].abs()),
            "LKJ grad[{i}] mismatch: {} vs {}",
            g_lkj_graph[i],
            g_lkj_cd[i]
        );
    }
    check_fd(&lkj_cd, &y_lkj, 1e-6, 1e-6, "lkj_cholesky_corr_k4");

    // Invalid LKJ eta <= 0 -> rejected cleanly.
    let bad_lkj = ModelGraph::from_stan_mir(lkj_mir, None, r#"{"K": 4, "eta": 0.0}"#)
        .unwrap()
        .compile_density();
    assert!(bad_lkj.is_err(), "expected error for LKJ eta <= 0");
}

#[test]
fn large_simplex_k1000_linear_lift_and_exact_parity() {
    use numenomics_ir::lift_stan_mir;

    let simplex_dir_dot_mir = r"
((functions_block ())
 (input_vars
  ((K <opaque> SInt)
   (weights <opaque> (SVector AoS (Var K)))
   (alpha <opaque> (SVector AoS (Var K)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id weights) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id alpha) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id phi) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
   (TargetPE (FunApp (StanLib dirichlet_lpdf (FnLpdf true) AoS) ((Var phi) (Var alpha))))
   (TargetPE (FunApp (StanLib dot_product FnPlain AoS) ((Var weights) (Var phi))))))
 (output_vars
  ((phi <opaque>
    ((out_unconstrained_st (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))))
     (out_constrained_st (SVector AoS (Var K)))
     (out_block Parameters) (out_trans Simplex))))))
";
    let simplex_vecnorm_mir = r"
((functions_block ())
 (input_vars
  ((K <opaque> SInt)
   (y <opaque> (SVector AoS (Var K)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id phi) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
   (TargetPE (FunApp (StanLib normal_lupdf (FnLpdf true) AoS) ((Var y) (Var phi) (Lit Real 1.0))))))
 (output_vars
  ((phi <opaque>
    ((out_unconstrained_st (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))))
     (out_constrained_st (SVector AoS (Var K)))
     (out_block Parameters) (out_trans Simplex))))))
";
    let simplex_mult_mir = r"
((functions_block ())
 (input_vars
  ((K <opaque> SInt)
   (y <opaque> (SArray SInt (Var K)))))
 (prepare_data
  ((Decl (decl_adtype DataOnly) (decl_id K) (decl_type (Sized SInt)) (initialize Default))
   (Decl (decl_adtype DataOnly) (decl_id y) (decl_type (Sized (SArray SInt (Var K)))) (initialize Default))))
 (log_prob
  ((Decl (decl_adtype AutoDiffable) (decl_id phi) (decl_type (Sized (SVector AoS (Var K)))) (initialize Default))
   (TargetPE (FunApp (StanLib multinomial_lupmf (FnLpdf true) AoS) ((Var y) (Var phi))))))
 (output_vars
  ((phi <opaque>
    ((out_unconstrained_st (SVector AoS (FunApp (StanLib Minus__ FnPlain AoS) ((Var K) (Lit Int 1)))))
     (out_constrained_st (SVector AoS (Var K)))
     (out_block Parameters) (out_trans Simplex))))))
";

    // Also test K=64 (at the structural cap) so both inlined structural mode (K <= 64)
    // and large capped mode (K = 1000) verify exact < 1e-12 density + gradient parity.
    for k in [64usize, 1000] {
        let alpha: Vec<f64> = (0..k).map(|i| 0.5 + 0.1 * (i % 5) as f64).collect();
        let weights: Vec<f64> = (0..k).map(|i| ((i + 1) as f64 * 0.7).sin()).collect();
        let y_int: Vec<usize> = (0..k).map(|i| (i % 3) + 1).collect();
        let data = serde_json::json!({ "K": k, "alpha": alpha, "weights": weights, "y": weights })
            .to_string();
        let data_int = serde_json::json!({ "K": k, "y": y_int }).to_string();

        let lifted_vec = lift_stan_mir(simplex_vecnorm_mir, None, &data).unwrap();
        assert_eq!(lifted_vec.graph.dim(), k - 1);
        let lifted_mult = lift_stan_mir(simplex_mult_mir, None, &data_int).unwrap();
        assert_eq!(lifted_mult.graph.dim(), k - 1);

        let mg = ModelGraph::from_stan_mir(simplex_dir_dot_mir, None, &data).unwrap();
        assert_eq!(mg.dim, k - 1);
        let cd = mg.compile_density().unwrap();
        let y_unc: Vec<f64> = (0..k - 1)
            .map(|i| 0.15 * ((i + 1) as f64 * 0.37).sin())
            .collect();
        let mut grad = vec![0.0; k - 1];
        let mut sc = DensityScratch::default();
        let lp = cd.log_density_grad(&y_unc, &mut grad, &mut sc);
        let (ref_lp, ref_grad) = ref_simplex_dirichlet_weighted(&y_unc, &alpha, &weights);
        assert!(
            (lp - ref_lp).abs() <= 1e-12 * (1.0 + ref_lp.abs()),
            "K={k} lp mismatch: got={lp} vs ref={ref_lp}"
        );
        let top = ref_grad.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
        for (i, (&g, &rg)) in grad.iter().zip(&ref_grad).enumerate() {
            assert!(
                (g - rg).abs() <= 1e-12 * top,
                "K={k} grad[{i}] mismatch: got={g} vs ref={rg}"
            );
        }
    }
}
