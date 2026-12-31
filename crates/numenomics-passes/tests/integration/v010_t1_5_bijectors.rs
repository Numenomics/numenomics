//! v0.10.0 Tier 1 track T1.5 — Bijectors & Plated Structured Supports verification suite.
//!
//! Verifies 1-for-1 compliance with `pudding/lean/src/NumenomicsPPL/BijectorsV010.lean`
//! (`pudding@7693f8fb`):
//! 1. `PositiveOrdered` (`positive_ordered[K]` and plated `positive_ordered[K][G]`)
//! 2. `ZeroSum` (`zero_sum[K]` and plated `zero_sum[K][G]` via orthonormal Helmert isometry)
//! 3. `SpdChol` (`chol_cov[D]`, rectangular `chol_cov[M, N]`, and plated `chol_cov[M, N][G]`)
//!    & Full `Spd` (`spd[D]` / `Σ = L Lᵀ`, exact Bartlett Jacobian, and plated `spd[D][G]`)
//! 4. `UnitVector` (`unit_vector[K]` and plated `unit_vector[K][G]` with radial Gaussian
//!    potential `-0.5 * ||z||^2`, `O(K)`-invariance, and near-zero norm guard)
//! 5. Vector-valued bounds (`LowerExp`, `UpperNegExp`, `IntervalLogit`) including broadcast,
//!    plate-indexed, parameter-dependent, and extreme-tail overflow safety.

#![allow(clippy::cast_precision_loss, clippy::similar_names)]

use numenomics_model::Posterior;
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::f64::consts::LN_2;

fn assert_close(a: f64, b: f64, tol: f64, label: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{label}: got {a:.12e}, expected {b:.12e} (diff={:.3e}, tol={tol:.1e})",
        (a - b).abs()
    );
}

/// Computes `log |det(A)|` for a square `n x n` row-major matrix via Gaussian elimination with
/// partial pivoting (independent test-only reference routine).
fn log_abs_det_dense(n: usize, mat: &[f64]) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let mut a = mat.to_vec();
    let mut log_det = 0.0;
    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        assert!(pivot_abs > 1e-14, "singular Jacobian matrix at col {k}");
        if pivot_row != k {
            for c in k..n {
                a.swap(k * n + c, pivot_row * n + c);
            }
        }
        let piv = a[k * n + k];
        log_det += piv.abs().ln();
        for r in (k + 1)..n {
            let factor = a[r * n + k] / piv;
            for c in (k + 1)..n {
                a[r * n + c] -= factor * a[k * n + c];
            }
        }
    }
    log_det
}

/// Computes `0.5 * log det(J^T J)` for an `m x n` (`m >= n`) row-major Jacobian `J`
/// (exact volume distortion for an immersion into a submanifold such as `ZeroSum`).
fn log_sqrt_gram_det(m: usize, n: usize, jac: &[f64]) -> f64 {
    let mut gram = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for r in 0..m {
                sum += jac[r * n + i] * jac[r * n + j];
            }
            gram[i * n + j] = sum;
        }
    }
    0.5 * log_abs_det_dense(n, &gram)
}

/// Central finite-difference verification of `ReducedPosterior` via `Evaluator::value_grad`.
fn verify_grad_fd(post: &ReducedPosterior, q: &[f64], label: &str) {
    let mut eval = post.evaluator();
    let mut g_analytic = vec![0.0; q.len()];
    let lp0 = eval
        .value_grad(q, &mut g_analytic)
        .as_finite()
        .unwrap_or_else(|| panic!("{label}: expected finite logp"));
    assert!(lp0.is_finite(), "{label}: non-finite logp {lp0}");
    let h = 1e-6;
    let mut dummy = vec![0.0; q.len()];
    for j in 0..q.len() {
        let mut qp = q.to_vec();
        let mut qm = q.to_vec();
        qp[j] += h;
        qm[j] -= h;
        let lp_p = eval
            .value_grad(&qp, &mut dummy)
            .as_finite()
            .unwrap_or_else(|| panic!("{label}: value_grad(+h) non-finite at {j}"));
        let lp_m = eval
            .value_grad(&qm, &mut dummy)
            .as_finite()
            .unwrap_or_else(|| panic!("{label}: value_grad(-h) non-finite at {j}"));
        let g_fd = (lp_p - lp_m) / (2.0 * h);
        assert_close(
            g_analytic[j],
            g_fd,
            1e-6 * (1.0 + g_analytic[j].abs()),
            &format!("{label} grad[{j}]"),
        );
    }
}

fn eval_finite(post: &ReducedPosterior, q: &[f64], label: &str) -> f64 {
    let mut eval = post.evaluator();
    let mut g = vec![0.0; q.len()];
    eval.value_grad(q, &mut g)
        .as_finite()
        .unwrap_or_else(|| panic!("{label}: expected finite logp"))
}

/// Computes the numerical Jacobian `dx / dq` (optionally projecting `x` to independent coordinates
/// `coord_proj`) via central finite differences and verifies `log|det J_num|` against
/// `forward_transform(q).1`.
fn verify_jacobian_fd(
    post: &ReducedPosterior,
    q: &[f64],
    coord_proj: impl Fn(&[f64]) -> Vec<f64>,
    is_immersion: bool,
    label: &str,
) {
    let (_, log_jac_analytic) = post
        .forward_transform(q)
        .unwrap_or_else(|e| panic!("{label}: forward_transform failed: {e}"));
    let n = q.len();
    let x0 = coord_proj(&post.forward_transform(q).expect("fwd").0);
    let m = x0.len();
    let mut jac = vec![0.0; m * n];
    let h = 1e-6;
    for j in 0..n {
        let mut qp = q.to_vec();
        let mut qm = q.to_vec();
        qp[j] += h;
        qm[j] -= h;
        let xp = coord_proj(&post.forward_transform(&qp).expect("fwd+h").0);
        let xm = coord_proj(&post.forward_transform(&qm).expect("fwd-h").0);
        for i in 0..m {
            jac[i * n + j] = (xp[i] - xm[i]) / (2.0 * h);
        }
    }
    let log_jac_fd = if is_immersion {
        log_sqrt_gram_det(m, n, &jac)
    } else {
        assert_eq!(m, n, "{label}: expected square Jacobian, got {m}x{n}");
        log_abs_det_dense(n, &jac)
    };
    assert_close(
        log_jac_analytic,
        log_jac_fd,
        1e-7 * (1.0 + log_jac_analytic.abs()),
        &format!("{label} log|det J|"),
    );
}

fn compile_and_bind(src: &str, bound: &BoundData) -> (numenomics_model::Model, ReducedPosterior) {
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, None).expect("compile .num");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    let post = ReducedPosterior::bind(plan, bound).expect("bind posterior");
    (model, post)
}

// ============================================================================
// 1. PositiveOrdered (`positive_ordered[K]` and plated `positive_ordered[K][G]`)
// ============================================================================

#[test]
fn positive_ordered_unplated_and_plated_roundtrip_jacobian_ad_and_ref_parity() {
    // Unplated K = 4
    let src = r"
model pos_ord[K]() {
    c: positive_ordered[K] ~ normal(2.0, 1.5)
}
";
    let bound = BoundData::new().with_dim("K", 4);
    let (model, post) = compile_and_bind(src, &bound);
    assert_eq!(post.layout().total_dim, 4);
    assert_eq!(post.constrained_dim(), 4);

    let q = [-0.8, 0.3, -1.1, 0.6];
    let (x, log_jac) = post.forward_transform(&q).expect("fwd");
    // Exact Lean formula: x_k = sum_{j <= k} exp(z_j), log|det J| = sum_k z_k
    let mut expected_acc = 0.0;
    for (k, (&qk, &xk)) in q.iter().zip(&x).enumerate() {
        expected_acc += qk.exp();
        assert_close(xk, expected_acc, 1e-13, &format!("posOrderedFwd[{k}]"));
        assert!(xk > 0.0);
        if k > 0 {
            assert!(x[k] > x[k - 1]);
        }
    }
    assert_close(log_jac, q.iter().sum(), 1e-13, "posOrderedJac_log_abs_det");

    // Round-trip inv(fwd(z)) == z and fwd(inv(x)) == x
    let q_rt = post.inverse_transform(&x).expect("inv");
    for (a, b) in q_rt.iter().zip(&q) {
        assert_close(*a, *b, 1e-12, "pos_ord inv(fwd(z))");
    }
    let x_direct = vec![0.4, 1.2, 3.7, 9.1];
    let z_from_x = post.inverse_transform(&x_direct).expect("inv(x)");
    let (x_rt, _) = post.forward_transform(&z_from_x).expect("fwd(inv(x))");
    for (a, b) in x_rt.iter().zip(&x_direct) {
        assert_close(*a, *b, 1e-12, "pos_ord fwd(inv(x))");
    }

    // Invalid inputs rejected
    assert!(post.inverse_transform(&[-0.1, 0.5, 1.0, 2.0]).is_err());
    assert!(post.inverse_transform(&[0.5, 0.5, 1.0, 2.0]).is_err());

    // Numerical Jacobian + AD gradient + Ref parity
    verify_jacobian_fd(&post, &q, <[f64]>::to_vec, false, "PositiveOrdered[4]");
    verify_grad_fd(&post, &q, "PositiveOrdered[4]");

    let ref_val = RefInterpreter::new(&model)
        .eval_log_density(
            &DataEnv::new().with_dim("K", 4),
            &ParamEnv::new().with_reals("c", x.clone()),
        )
        .as_finite()
        .expect("finite ref logp");
    let post_lp = eval_finite(&post, &q, "PositiveOrdered[4]");
    assert_close(
        post_lp,
        ref_val + log_jac,
        1e-11,
        "PositiveOrdered[4] ref parity",
    );

    // Plated positive_ordered[K][G] (G = 3, K = 4)
    let plated_src = r"
model pos_ord_plated[G, K]() {
    c: positive_ordered[K][G] ~ normal(1.5, 2.0)
}
";
    let bound_p = BoundData::new().with_dim("G", 3).with_dim("K", 4);
    let (_, post_p) = compile_and_bind(plated_src, &bound_p);
    assert_eq!(post_p.layout().total_dim, 12);
    assert_eq!(post_p.constrained_dim(), 12);

    let qp = [
        -0.5, 0.2, -0.3, 0.7, 0.1, -0.9, 0.4, -0.2, -0.6, 0.8, 0.0, -0.4,
    ];
    let (xp, lj_p) = post_p.forward_transform(&qp).expect("plated fwd");
    assert_close(
        lj_p,
        qp.iter().sum(),
        1e-13,
        "plated PositiveOrdered log_jac",
    );
    for row in xp.as_chunks::<4>().0 {
        assert!(row[0] > 0.0 && row.windows(2).all(|w| w[1] > w[0]));
    }
    let qp_rt = post_p.inverse_transform(&xp).expect("plated inv");
    for (a, b) in qp_rt.iter().zip(&qp) {
        assert_close(*a, *b, 1e-12, "plated PositiveOrdered round-trip");
    }
    verify_jacobian_fd(
        &post_p,
        &qp,
        <[f64]>::to_vec,
        false,
        "PositiveOrdered[4][3]",
    );
    verify_grad_fd(&post_p, &qp, "PositiveOrdered[4][3]");
}

// ============================================================================
// 2. ZeroSum (`zero_sum[K]` and Plated `zero_sum[K][G]`)
// ============================================================================

#[test]
fn zero_sum_plated_and_unplated_helmert_isometry_roundtrip_and_ad() {
    // Plated via `zero_sum[K][G]` AND via explicit `plate g in G { b[g]: zero_sum[K] ~ ... }`
    let src = r"
model zero_sum_plated[G, K]() {
    a: zero_sum[K][G] ~ normal(0.0, 1.3)
    plate g in G {
        b[g]: zero_sum[K] ~ student_t(4.0, 0.2, 0.9)
    }
}
";
    let g_len = 3usize;
    let k_len = 5usize;
    let bound = BoundData::new().with_dim("G", g_len).with_dim("K", k_len);
    let (model, post) = compile_and_bind(src, &bound);
    let u_per_var = g_len * (k_len - 1);
    let c_per_var = g_len * k_len;
    assert_eq!(post.layout().total_dim, 2 * u_per_var);
    assert_eq!(post.constrained_dim(), 2 * c_per_var);

    let q: Vec<f64> = (0..2 * u_per_var)
        .map(|i| ((i as f64) * 0.73 - 3.1).sin() * 1.4)
        .collect();
    let (x, log_jac) = post.forward_transform(&q).expect("zero_sum fwd");
    assert_close(log_jac, 0.0, 1e-14, "plated ZeroSum log|J| == 0");

    // Verify exact Helmert isometry (||x_g||_2^2 == ||u_g||_2^2) and sum(x_g) == 0 per group
    for var_idx in 0..2 {
        let u_var = &q[var_idx * u_per_var..(var_idx + 1) * u_per_var];
        let x_var = &x[var_idx * c_per_var..(var_idx + 1) * c_per_var];
        for g in 0..g_len {
            let ug = &u_var[g * (k_len - 1)..(g + 1) * (k_len - 1)];
            let xg = &x_var[g * k_len..(g + 1) * k_len];
            let sum_x: f64 = xg.iter().sum();
            assert_close(sum_x, 0.0, 1e-12, "platedZeroSumFwd_sum_zero");
            let norm_sq_x: f64 = xg.iter().map(|v| v * v).sum();
            let norm_sq_u: f64 = ug.iter().map(|v| v * v).sum();
            assert_close(norm_sq_x, norm_sq_u, 1e-12, "platedZeroSumFwd_isometry");
        }
    }

    // Round-trip inv(fwd(z)) == z and fwd(inv(x)) == x
    let q_rt = post.inverse_transform(&x).expect("zero_sum inv");
    for (a, b) in q_rt.iter().zip(&q) {
        assert_close(*a, *b, 1e-12, "plated ZeroSum inv(fwd(z))");
    }
    let (x_rt, _) = post.forward_transform(&q_rt).expect("fwd(inv(x))");
    for (a, b) in x_rt.iter().zip(&x) {
        assert_close(*a, *b, 1e-12, "plated ZeroSum fwd(inv(x))");
    }

    // Numerical Gram Jacobian (isometry => 0.5 * log det(J^T J) == 0) + AD + Ref parity
    verify_jacobian_fd(&post, &q, <[f64]>::to_vec, true, "PlatedZeroSum[5][3]");
    verify_grad_fd(&post, &q, "PlatedZeroSum[5][3]");

    let ref_val = RefInterpreter::new(&model)
        .eval_log_density(
            &DataEnv::new().with_dim("G", g_len).with_dim("K", k_len),
            &ParamEnv::new()
                .with_reals("a", x[..c_per_var].to_vec())
                .with_reals("b", x[c_per_var..].to_vec()),
        )
        .as_finite()
        .expect("finite ref logp");
    let post_lp = eval_finite(&post, &q, "PlatedZeroSum[5][3]");
    assert_close(post_lp, ref_val, 1e-11, "PlatedZeroSum ref parity");
}

// ============================================================================
// 3. SpdChol (`chol_cov[D]` & rectangular `chol_cov[M, N]`) & Full `Spd` (`spd[D]`)
// ============================================================================

#[test]
fn spd_chol_square_rectangular_and_plated_roundtrip_jacobian_and_ad() {
    // Rectangular M=5, N=3 (`u_len = 5*3 - 3*2/2 = 12`) + plated square G=2, D=3 (`u_len = 2*6 = 12`)
    let src = r"
model chol_cov_test[G, M, N, D](y: real[G, D]) {
    L_rect: chol_cov[M, N] ~ normal(0.0, 1.5)
    L_sq: chol_cov[D][G] ~ flat()
    plate g in G {
        observe y[g] ~ mv_normal_chol(0.0, L_sq[g])
    }
    potential(L_sq) += -0.25 * sum(L_sq * L_sq)
}
";
    let y_data = vec![0.4, -0.9, 1.2, -0.6, 0.8, -0.3];
    let bound = BoundData::new()
        .with_dim("G", 2)
        .with_dim("M", 5)
        .with_dim("N", 3)
        .with_dim("D", 3)
        .with_reals("y", y_data.clone());
    let (model, post) = compile_and_bind(src, &bound);
    assert_eq!(post.layout().total_dim, 12 + 2 * 6);
    assert_eq!(post.constrained_dim(), 15 + 2 * 9);

    let q: Vec<f64> = (0..24)
        .map(|i| 0.35 * (f64::from(i) * 1.1 - 2.0).cos())
        .collect();
    let (x, log_jac) = post.forward_transform(&q).expect("chol_cov fwd");

    // Verify rectangular L_rect (5x3) lower-triangular + positive diagonal + exact log_jac
    let l_rect = &x[0..15];
    for i in 0..5 {
        for j in 0..3 {
            let v = l_rect[i * 3 + j];
            if i < j {
                assert_close(v, 0.0, 1e-15, "L_rect upper zero");
            } else if i == j {
                assert!(v > 0.0, "L_rect positive diag");
            }
        }
    }
    // Analytic log_jac = sum of diagonal z's of L_rect (indices 0, 2, 5) + 2 square 3x3 diag z's (0, 2, 5)
    let expected_lj =
        (q[0] + q[2] + q[5]) + (q[12] + q[12 + 2] + q[12 + 5]) + (q[18] + q[18 + 2] + q[18 + 5]);
    assert_close(log_jac, expected_lj, 1e-13, "SpdChol exact log_jac");

    // Round-trip inv(fwd(z)) == z and fwd(inv(x)) == x
    let q_rt = post.inverse_transform(&x).expect("chol_cov inv");
    for (a, b) in q_rt.iter().zip(&q) {
        assert_close(*a, *b, 1e-12, "SpdChol inv(fwd(z))");
    }
    let (x_rt, _) = post.forward_transform(&q_rt).expect("fwd(inv(x))");
    for (a, b) in x_rt.iter().zip(&x) {
        assert_close(*a, *b, 1e-12, "SpdChol fwd(inv(x))");
    }

    // Reject upper-triangular non-zero or non-positive diagonal
    let mut bad_upper = x.clone();
    bad_upper[1] = 0.25; // (0, 1) of L_rect
    assert!(post.inverse_transform(&bad_upper).is_err());
    let mut bad_diag = x.clone();
    bad_diag[0] = -0.1;
    assert!(post.inverse_transform(&bad_diag).is_err());

    // Numerical Jacobian on packed lower-triangular coordinates + AD + Ref parity
    let pack_all = |xs: &[f64]| -> Vec<f64> {
        let mut packed = Vec::with_capacity(24);
        // L_rect: 5x3
        for i in 0..5 {
            for j in 0..=i.min(2) {
                packed.push(xs[i * 3 + j]);
            }
        }
        // 2x L_sq: 3x3
        for g in 0..2 {
            let off = 15 + g * 9;
            for i in 0..3 {
                for j in 0..=i {
                    packed.push(xs[off + i * 3 + j]);
                }
            }
        }
        packed
    };
    verify_jacobian_fd(&post, &q, pack_all, false, "SpdChol rect(5x3)+plated(3x3)");
    verify_grad_fd(&post, &q, "SpdChol rect(5x3)+plated(3x3)");

    let ref_val = RefInterpreter::new(&model)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("G", 2)
                .with_dim("M", 5)
                .with_dim("N", 3)
                .with_dim("D", 3)
                .with_reals("y", y_data),
            &ParamEnv::new()
                .with_reals("L_rect", x[0..15].to_vec())
                .with_reals("L_sq", x[15..].to_vec()),
        )
        .as_finite()
        .expect("finite ref logp");
    let post_lp = eval_finite(&post, &q, "SpdChol");
    assert_close(post_lp, ref_val + log_jac, 1e-11, "SpdChol ref parity");
}

#[test]
fn spd_full_bartlett_jacobian_plated_roundtrip_and_ad() {
    let src = r"
model spd_test[G, D](y: real[G, D]) {
    Sigma: spd[D][G] ~ flat()
    plate g in G {
        observe y[g] ~ mv_normal(0.0, Sigma[g])
    }
    potential(Sigma) += -0.1 * sum(Sigma * Sigma)
}
";
    let g_len = 2usize;
    let d = 4usize;
    let y_data = vec![0.3, -0.7, 1.1, -0.2, -0.5, 0.9, -0.4, 0.6];
    let bound = BoundData::new()
        .with_dim("G", g_len)
        .with_dim("D", d)
        .with_reals("y", y_data.clone());
    let (model, post) = compile_and_bind(src, &bound);
    let u_mat = d * (d + 1) / 2; // 10
    assert_eq!(post.layout().total_dim, g_len * u_mat);
    assert_eq!(post.constrained_dim(), g_len * d * d);

    let q: Vec<f64> = (0..g_len * u_mat)
        .map(|i| 0.3 * ((i as f64) * 0.85 - 1.7).sin())
        .collect();
    let (x, log_jac) = post.forward_transform(&q).expect("spd fwd");

    // Verify exact Bartlett formula from `BijectorsV010.lean` (`spdBijectorJac_log_abs_det`):
    // `log|det J| = sum_g (D * ln 2 + sum_{i=0}^{D-1} (D - i + 1) * z_{g, i, i})`
    let mut expected_lj = 0.0;
    for g in 0..g_len {
        let ug = &q[g * u_mat..(g + 1) * u_mat];
        expected_lj += (d as f64) * LN_2;
        for i in 0..d {
            let diag_idx = i * (i + 1) / 2 + i;
            expected_lj += ((d - i + 1) as f64) * ug[diag_idx];
        }
        // Check symmetry of Σ_g
        let sg = &x[g * d * d..(g + 1) * d * d];
        for i in 0..d {
            assert!(sg[i * d + i] > 0.0, "SPD positive diag");
            for j in (i + 1)..d {
                assert_close(sg[i * d + j], sg[j * d + i], 1e-14, "SPD symmetry");
            }
        }
    }
    assert_close(log_jac, expected_lj, 1e-12, "Spd Bartlett log|det J|");

    // Round-trip inv(fwd(z)) == z and fwd(inv(x)) == x
    let q_rt = post.inverse_transform(&x).expect("spd inv");
    for (a, b) in q_rt.iter().zip(&q) {
        assert_close(*a, *b, 1e-11, "Spd inv(fwd(z))");
    }
    let (x_rt, _) = post.forward_transform(&q_rt).expect("fwd(inv(x))");
    for (a, b) in x_rt.iter().zip(&x) {
        assert_close(*a, *b, 1e-11, "Spd fwd(inv(x))");
    }

    // Reject non-symmetric and non-PD matrices
    let mut bad_asym = x.clone();
    bad_asym[1] += 0.5;
    assert!(post.inverse_transform(&bad_asym).is_err());
    let mut bad_npd = x.clone();
    bad_npd[0] = -1.0;
    assert!(post.inverse_transform(&bad_npd).is_err());

    // Numerical Bartlett Jacobian in packed lower-triangular coordinates + AD + Ref parity
    let pack_spd = |xs: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(g_len * u_mat);
        for g in 0..g_len {
            let off = g * d * d;
            for i in 0..d {
                for j in 0..=i {
                    out.push(xs[off + i * d + j]);
                }
            }
        }
        out
    };
    verify_jacobian_fd(&post, &q, pack_spd, false, "Spd[4][2] Bartlett");
    verify_grad_fd(&post, &q, "Spd[4][2] Bartlett");

    let ref_val = RefInterpreter::new(&model)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("G", g_len)
                .with_dim("D", d)
                .with_reals("y", y_data),
            &ParamEnv::new().with_reals("Sigma", x.clone()),
        )
        .as_finite()
        .expect("finite ref logp");
    let post_lp = eval_finite(&post, &q, "Spd[4][2]");
    assert_close(post_lp, ref_val + log_jac, 1e-10, "Spd[4][2] ref parity");
}

// ============================================================================
// 4. UnitVector (`unit_vector[K]` & Plated `unit_vector[K][G]`)
// ============================================================================

#[test]
fn unit_vector_plated_radial_potential_orthogonal_invariance_zero_guard_and_ad() {
    let src = r"
model unit_vec_test[G, K](dir_target: real[K]) {
    u: unit_vector[K][G] ~ normal(0.0, 1.2)
    potential(u) += sum(u * dir_target)
}
";
    let g_len = 2usize;
    let k_len = 4usize;
    let bound = BoundData::new()
        .with_dim("G", g_len)
        .with_dim("K", k_len)
        .with_reals("dir_target", vec![0.5, -0.3, 0.7, 0.1]);
    let (model, post) = compile_and_bind(src, &bound);
    assert_eq!(post.layout().total_dim, g_len * k_len);
    assert_eq!(post.constrained_dim(), g_len * k_len);

    let q = [1.2, -0.7, 0.5, 0.9, -0.4, 1.1, -0.8, 0.3];
    let (x, log_pot) = post.forward_transform(&q).expect("unit_vec fwd");

    // Verify unit sphere membership and exact radial Gaussian potential `-0.5 * ||z||_2^2`
    let expected_pot: f64 = -0.5 * q.iter().map(|v| v * v).sum::<f64>();
    assert_close(log_pot, expected_pot, 1e-13, "unitVecRadialPotential");
    for row in x.chunks_exact(k_len) {
        let norm_sq: f64 = row.iter().map(|v| v * v).sum();
        assert_close(norm_sq, 1.0, 1e-13, "unitVecProj_norm_sq_eq_one");
    }

    // Orthogonal equivariance & invariance under a Givens rotation Q in O(4):
    let theta = 0.73_f64;
    let (c, s) = (theta.cos(), theta.sin());
    let rotate = |v: &[f64]| -> Vec<f64> {
        let mut out = Vec::with_capacity(v.len());
        for row in v.as_chunks::<4>().0 {
            out.push(c * row[0] - s * row[1]);
            out.push(s * row[0] + c * row[1]);
            out.push(c * row[2] - s * row[3]);
            out.push(s * row[2] + c * row[3]);
        }
        out
    };
    let q_rot = rotate(&q);
    let (x_rot, pot_rot) = post.forward_transform(&q_rot).expect("rot fwd");
    assert_close(
        pot_rot,
        log_pot,
        1e-13,
        "unitVecRadialPotential_orthogonal_invariant",
    );
    let expected_x_rot = rotate(&x);
    for (a, b) in x_rot.iter().zip(&expected_x_rot) {
        assert_close(*a, *b, 1e-13, "unitVecProj_orthogonal_equivariant");
    }

    // Canonical right-inverse: fwd(inv(x)) == x
    let z_canon = post.inverse_transform(&x).expect("unit_vec inv");
    let (x_rt, pot_canon) = post.forward_transform(&z_canon).expect("fwd(inv(x))");
    for (a, b) in x_rt.iter().zip(&x) {
        assert_close(*a, *b, 1e-13, "unit_vec fwd(inv(x))");
    }
    assert_close(
        pot_canon,
        -0.5 * (g_len as f64),
        1e-13,
        "unit_vec canonical potential",
    );

    // Guard near ||z|| == 0: MUST fail cleanly (no division-by-zero NaN leak)
    let q_zero = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    assert!(post.forward_transform(&q_zero).is_err());
    let mut eval = post.evaluator();
    let mut g_buf = vec![0.0; q.len()];
    assert!(eval.value_grad(&q_zero, &mut g_buf).as_finite().is_none());

    let q_tiny = [1e-20, -1e-20, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    assert!(post.forward_transform(&q_tiny).is_err());
    assert!(eval.value_grad(&q_tiny, &mut g_buf).as_finite().is_none());

    // Invalid non-unit vector rejected in inverse
    let mut bad_x = x.clone();
    bad_x[0] *= 2.0;
    assert!(post.inverse_transform(&bad_x).is_err());

    // Exact reverse-mode AD + Ref parity
    verify_grad_fd(&post, &q, "UnitVector[4][2]");
    let ref_val = RefInterpreter::new(&model)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("G", g_len)
                .with_dim("K", k_len)
                .with_reals("dir_target", vec![0.5, -0.3, 0.7, 0.1]),
            &ParamEnv::new().with_reals("u", x.clone()),
        )
        .as_finite()
        .expect("finite ref logp");
    let post_lp = eval_finite(&post, &q, "UnitVector[4][2]");
    assert_close(post_lp, ref_val + log_pot, 1e-11, "UnitVector ref parity");
}

// ============================================================================
// 5. Vector-Valued Bounds (`LowerExp`, `UpperNegExp`, `IntervalLogit`)
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn vector_valued_bounds_broadcast_plated_param_dependent_and_overflow_safe() {
    // Tests vectorized lower(lo)[K], upper(hi)[K], interval(lo, hi)[K],
    // 2D broadcast interval(lo, hi_2d)[G, K], and plate-indexed interval(lo[k], hi[k]).
    let src = r"
model vec_bounds[G, K](lo: real[K], hi: real[K], hi_mat: real[G, K]) {
    a: lower(lo)[K] ~ normal(0.0, 2.0)
    b: upper(hi)[K] ~ normal(0.0, 2.0)
    c: interval(lo, hi)[K] ~ normal(0.0, 2.0)
    d: interval(lo, hi_mat)[G, K] ~ normal(0.0, 2.0)
    plate k in K {
        e[k]: interval(lo[k], hi[k]) ~ normal(0.0, 2.0)
    }
}
";
    let lo = vec![-2.0, 0.5, 3.0];
    let hi = vec![1.0, 4.5, 10.0];
    let hi_mat = vec![1.5, 3.5, 8.0, 2.5, 6.0, 12.0];
    let bound = BoundData::new()
        .with_dim("G", 2)
        .with_dim("K", 3)
        .with_reals("lo", lo.clone())
        .with_reals("hi", hi.clone())
        .with_reals("hi_mat", hi_mat.clone());
    let (model, post) = compile_and_bind(src, &bound);
    // 3 + 3 + 3 + 6 + 3 = 18
    assert_eq!(post.layout().total_dim, 18);
    assert_eq!(post.constrained_dim(), 18);

    let q: Vec<f64> = (0..18)
        .map(|i| 0.8 * (f64::from(i) * 0.9 - 2.3).cos())
        .collect();
    let (x, log_jac) = post.forward_transform(&q).expect("vec_bounds fwd");

    // Verify per-element support constraints
    for k in 0..3 {
        assert!(x[k] > lo[k], "a[{k}] > lo[{k}]");
        assert!(x[3 + k] < hi[k], "b[{k}] < hi[{k}]");
        assert!(x[6 + k] > lo[k] && x[6 + k] < hi[k], "c[{k}] in (lo, hi)");
        assert!(x[15 + k] > lo[k] && x[15 + k] < hi[k], "e[{k}] in (lo, hi)");
    }
    for g in 0..2 {
        for k in 0..3 {
            let v = x[9 + g * 3 + k];
            assert!(
                v > lo[k] && v < hi_mat[g * 3 + k],
                "d[{g},{k}] in (lo, hi_mat)"
            );
        }
    }

    // Round-trip inv(fwd(z)) == z and fwd(inv(x)) == x
    let q_rt = post.inverse_transform(&x).expect("vec_bounds inv");
    for (a, b) in q_rt.iter().zip(&q) {
        assert_close(*a, *b, 1e-12, "vec_bounds inv(fwd(z))");
    }
    let (x_rt, _) = post.forward_transform(&q_rt).expect("fwd(inv(x))");
    for (a, b) in x_rt.iter().zip(&x) {
        assert_close(*a, *b, 1e-12, "vec_bounds fwd(inv(x))");
    }

    // Reject out-of-bounds element in inverse
    let mut bad_x = x.clone();
    bad_x[7] = lo[1] - 0.1;
    assert!(post.inverse_transform(&bad_x).is_err());

    // Numerical Jacobian + AD + Ref parity
    verify_jacobian_fd(&post, &q, <[f64]>::to_vec, false, "VectorValuedBounds");
    verify_grad_fd(&post, &q, "VectorValuedBounds");

    let ref_val = RefInterpreter::new(&model)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("G", 2)
                .with_dim("K", 3)
                .with_reals("lo", lo.clone())
                .with_reals("hi", hi.clone())
                .with_reals("hi_mat", hi_mat.clone()),
            &ParamEnv::new()
                .with_reals("a", x[0..3].to_vec())
                .with_reals("b", x[3..6].to_vec())
                .with_reals("c", x[6..9].to_vec())
                .with_reals("d", x[9..15].to_vec())
                .with_reals("e", x[15..18].to_vec()),
        )
        .as_finite()
        .expect("finite ref logp");
    let post_lp = eval_finite(&post, &q, "VectorValuedBounds");
    assert_close(
        post_lp,
        ref_val + log_jac,
        1e-11,
        "VectorValuedBounds ref parity",
    );

    // Overflow-safe extreme-tail log-sigmoid test (`z = +-500` must stay finite, never NaN/Inf)
    let extreme_src = r"
model extreme_interval[K](lo: real[K], hi: real[K]) {
    x: interval(lo, hi)[K] ~ normal(0.0, 10.0)
}
";
    let bound_ex = BoundData::new()
        .with_dim("K", 3)
        .with_reals("lo", lo.clone())
        .with_reals("hi", hi.clone());
    let (_, post_ex) = compile_and_bind(extreme_src, &bound_ex);
    let q_extreme = [-500.0, 0.0, 500.0];
    let (x_ex, lj_ex) = post_ex.forward_transform(&q_extreme).expect("extreme fwd");
    assert!(
        x_ex.iter().all(|v| v.is_finite()),
        "finite x at +-500: {x_ex:?}"
    );
    assert!(lj_ex.is_finite(), "finite log_jac at +-500: {lj_ex}");
    // Exact asymptotic value: log(U_i - L_i) - |z_i| for |z_i| = 500
    let expected_ex = (hi[0] - lo[0]).ln() - 500.0 + (hi[1] - lo[1]).ln() - 2.0 * LN_2
        + (hi[2] - lo[2]).ln()
        - 500.0;
    assert_close(
        lj_ex,
        expected_ex,
        1e-11,
        "overflow-safe branch-wise log_sigmoid",
    );

    // Parameter-dependent vector bounds: `lo: real[K]`, `hi: lower(lo)[K]`, `mid: interval(lo, hi)[K]`
    let dep_src = r"
model dep_vec_bounds[K]() {
    lo: real[K] ~ normal(0.0, 1.0)
    hi: lower(lo)[K] ~ normal(2.0, 1.5)
    mid: interval(lo, hi)[K] ~ normal(0.5, 1.0)
}
";
    let bound_dep = BoundData::new().with_dim("K", 3);
    let (_, post_dep) = compile_and_bind(dep_src, &bound_dep);
    let q_dep = [-0.5, 0.2, 0.7, 0.1, -0.3, 0.5, -0.4, 0.6, -0.2];
    verify_grad_fd(&post_dep, &q_dep, "ParamDependentVectorBounds[3]");
}

// ============================================================================
// 6. Astra R1 Regressions (repeated dims, underflow/absorption, zero dims, O(N))
// ============================================================================

#[test]
fn repeated_dim_square_matrix_bounds_select_all_entries_and_route_gradients() {
    // Data-bound asymmetric square matrix `x: lower(lo)[K, K]` and `y: interval(lo, hi)[K, K]`
    let src = r"
model repeated_dim_data[K](lo: real[K, K], hi: real[K, K]) {
    x: lower(lo)[K, K] ~ flat()
    y: interval(lo, hi)[K, K] ~ flat()
    potential(x) += -0.125 * sum(x * x)
    potential(y) += -0.125 * sum(y * y)
}
";
    let lo = vec![1.0, 2.0, 3.0, 4.0];
    let hi = vec![5.0, 8.0, 9.0, 14.0];
    let bound = BoundData::new()
        .with_dim("K", 2)
        .with_reals("lo", lo.clone())
        .with_reals("hi", hi.clone());
    let (model, post) = compile_and_bind(src, &bound);

    // At q = 0: x_ij = lo_ij + exp(0) = lo_ij + 1 -> [[2, 3], [4, 5]] (NOT [[2, 2], [5, 5]]!)
    //           y_ij = 0.5 * (lo_ij + hi_ij) -> [[3, 5], [6, 9]]
    let q_zero = [0.0; 8];
    let (x, log_jac) = post.forward_transform(&q_zero).expect("repeated dim fwd");
    let expected_x = [2.0, 3.0, 4.0, 5.0, 3.0, 5.0, 6.0, 9.0];
    for (i, (&got, &exp)) in x.iter().zip(&expected_x).enumerate() {
        assert_close(got, exp, 1e-13, &format!("repeated_dim_data x[{i}]"));
    }
    let q_rt = post.inverse_transform(&x).expect("repeated dim inv");
    for (i, &v) in q_rt.iter().enumerate() {
        assert_close(v, 0.0, 1e-13, &format!("repeated_dim_data inv[{i}]"));
    }

    // Verify RefInterpreter parity with an asymmetric value that passes true bounds [[1,2],[3,4]]
    // (`x = [1.5, 2.5, 3.5, 4.5]`) and would FAIL if diagonal bounds [[1,1],[4,4]] were used!
    let ref_val = RefInterpreter::new(&model)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("K", 2)
                .with_reals("lo", lo.clone())
                .with_reals("hi", hi.clone()),
            &ParamEnv::new()
                .with_reals("x", x[0..4].to_vec())
                .with_reals("y", x[4..8].to_vec()),
        )
        .as_finite()
        .expect("finite ref logp for repeated [K, K] bounds");
    let post_lp = eval_finite(&post, &q_zero, "repeated_dim_data");
    assert_close(
        post_lp,
        ref_val + log_jac,
        1e-11,
        "repeated_dim_data ref parity",
    );

    // Explicitly verify RefInterpreter rejects x[0,1] = 1.5 <= lo[0,1] = 2.0 (would be accepted if lo[0,0]=1.0 were used!)
    let bad_offdiag = RefInterpreter::new(&model).eval_log_density(
        &DataEnv::new()
            .with_dim("K", 2)
            .with_reals("lo", lo)
            .with_reals("hi", hi),
        &ParamEnv::new()
            .with_reals("x", vec![1.5, 1.5, 4.5, 4.5])
            .with_reals("y", vec![3.0, 5.0, 6.0, 9.0]),
    );
    assert!(
        bad_offdiag.as_finite().is_none(),
        "RefInterpreter must reject x[0,1]=1.5 <= lo[0,1]=2.0"
    );

    // Parameter-dependent asymmetric square matrix bounds:
    // `lo: real[K, K]` and `x: lower(lo)[K, K]` — verify constrained entries AND exact AD
    // gradients for off-diagonal `lo[0,1]` and `lo[1,0]`!
    let dep_src = r"
model repeated_dim_param[K](target: real[K, K]) {
    lo: real[K, K] ~ flat()
    x: lower(lo)[K, K] ~ flat()
    potential(lo) += -0.125 * sum(lo * lo)
    potential(x) += -0.5 * sum((x - target) * (x - target))
}
";
    let bound_dep = BoundData::new()
        .with_dim("K", 2)
        .with_reals("target", vec![1.0, 5.0, -3.0, 2.0]);
    let (_, post_dep) = compile_and_bind(dep_src, &bound_dep);
    // q = [lo00, lo01, lo10, lo11, u00, u01, u10, u11]
    let q_dep = [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0];
    let (x_dep, _) = post_dep.forward_transform(&q_dep).expect("dep [K,K] fwd");
    assert_close(x_dep[4], 2.0, 1e-13, "dep x[0,0]");
    assert_close(x_dep[5], 3.0, 1e-13, "dep x[0,1]");
    assert_close(x_dep[6], 4.0, 1e-13, "dep x[1,0]");
    assert_close(x_dep[7], 5.0, 1e-13, "dep x[1,1]");
    verify_grad_fd(&post_dep, &q_dep, "ParamDependentRepeatedDim[K, K]");
    // Also exercise ModelGraph lowering on repeated-dim param-dependent bounds
    let mg = post_dep
        .build_model_graph(&bound_dep, "repeated_dim_param")
        .expect("model_graph for [K, K] dep");
    assert_eq!(mg.dim, 8);
}

#[test]
#[allow(clippy::too_many_lines)]
fn compiled_positive_ordered_spd_chol_and_spd_reject_underflow_and_absorption() {
    // 1. PositiveOrdered: q = [0.0, -40.0] (FP absorption) and q = [-1000.0] (underflow)
    let po_src = r"
model po_guard[K]() {
    x: positive_ordered[K] ~ normal(0.0, 2.0)
}
";
    let (po_m2, po2) = compile_and_bind(po_src, &BoundData::new().with_dim("K", 2));
    assert!(po2.forward_transform(&[0.0, -40.0]).is_err());
    let mut eval_po2 = po2.evaluator();
    let mut g2 = [0.0; 2];
    assert!(
        eval_po2
            .value_grad(&[0.0, -40.0], &mut g2)
            .as_finite()
            .is_none(),
        "PositiveOrdered value_grad must reject FP absorption [0.0, -40.0]"
    );
    assert!(
        RefInterpreter::new(&po_m2)
            .eval_log_density(
                &DataEnv::new().with_dim("K", 2),
                &ParamEnv::new().with_reals("x", vec![1.0, 1.0]),
            )
            .as_finite()
            .is_none()
    );

    let (_, po1) = compile_and_bind(po_src, &BoundData::new().with_dim("K", 1));
    assert!(po1.forward_transform(&[-1000.0]).is_err());
    let mut eval_po1 = po1.evaluator();
    let mut g1 = [0.0; 1];
    assert!(
        eval_po1
            .value_grad(&[-1000.0], &mut g1)
            .as_finite()
            .is_none(),
        "PositiveOrdered value_grad must reject underflow [-1000.0]"
    );

    // 2. SpdChol: q = [-1000.0] underflows L_00 to 0.0
    let sc_src = r"
model sc_guard[D]() {
    L: chol_cov[D, D] ~ flat()
    potential(L) += -0.125 * sum(L * L)
}
";
    let (_, sc1) = compile_and_bind(sc_src, &BoundData::new().with_dim("D", 1));
    assert!(sc1.forward_transform(&[-1000.0]).is_err());
    let mut eval_sc1 = sc1.evaluator();
    assert!(
        eval_sc1
            .value_grad(&[-1000.0], &mut g1)
            .as_finite()
            .is_none(),
        "SpdChol value_grad must reject diagonal underflow [-1000.0]"
    );

    // 3. Spd: q = [-400.0] underflows Sigma_00 = exp(-400)^2 to 0.0, and
    //    D = 2 q = [20.0, 20.0, -40.0] absorbs L_11^2 into L_10^2
    let spd_src = r"
model spd_guard[D]() {
    S: spd[D] ~ flat()
    potential(S) += -0.1 * sum(S * S)
}
";
    let (_, spd1) = compile_and_bind(spd_src, &BoundData::new().with_dim("D", 1));
    assert!(spd1.forward_transform(&[-400.0]).is_err());
    let mut eval_spd1 = spd1.evaluator();
    assert!(
        eval_spd1
            .value_grad(&[-400.0], &mut g1)
            .as_finite()
            .is_none(),
        "Spd value_grad must reject Sigma_00 underflow [-400.0]"
    );

    let (_, spd2) = compile_and_bind(spd_src, &BoundData::new().with_dim("D", 2));
    let q_absorb = [20.0, 20.0, -40.0];
    assert!(spd2.forward_transform(&q_absorb).is_err());
    let mut eval_spd2 = spd2.evaluator();
    let mut g3 = [0.0; 3];
    assert!(
        eval_spd2
            .value_grad(&q_absorb, &mut g3)
            .as_finite()
            .is_none(),
        "Spd 2x2 value_grad must reject FP absorption [20.0, 20.0, -40.0]"
    );

    // 4. Opus R2 regression: near-singular rounded Σ = L Lᵀ that passes per-row
    //    `Σ_ii - off_sq > 0` yet fails Cholesky PD factorization must be rejected across
    //    `forward_transform`, compiled `value_grad`, AND `ModelGraph`, while preserving exact
    //    AD gradients on ordinary PD points.
    let q_r2_d2 = [
        -0.476_061_473_293_768_7,
        -1.909_090_164_533_801_6,
        -17.655_113_749_241_092,
    ];
    let bound_d2 = BoundData::new().with_dim("D", 2);
    assert!(
        spd2.forward_transform(&q_r2_d2).is_err(),
        "Spd D=2 forward_transform must reject indefinite rounded Σ"
    );
    assert!(
        eval_spd2
            .value_grad(&q_r2_d2, &mut g3)
            .as_finite()
            .is_none(),
        "Spd D=2 compiled value_grad must reject indefinite rounded Σ"
    );
    let mg2 = spd2
        .build_model_graph(&bound_d2, "spd_guard_d2")
        .expect("ModelGraph D=2");
    let cd_mg2 = numenomics_ir::CompiledDensity::compile(&mg2.graph).expect("compile mg D=2");
    let mut sc2 = numenomics_ir::DensityScratch::default();
    let mut g_mg2 = [0.0; 3];
    let lp_mg2 = cd_mg2.log_density_grad(&q_r2_d2, &mut g_mg2, &mut sc2);
    assert!(
        !lp_mg2.is_finite(),
        "Spd D=2 ModelGraph must reject indefinite rounded Σ, got {lp_mg2}"
    );
    // Verify exact AD gradient parity on an ordinary PD point for D=2
    let q_ok_d2 = [0.25, -0.4, 0.15];
    verify_grad_fd(&spd2, &q_ok_d2, "Spd D=2 PD guard AD");
    let lp_post2 = eval_spd2
        .value_grad(&q_ok_d2, &mut g3)
        .as_finite()
        .expect("finite D=2 PD");
    let lp_mg2_ok = cd_mg2.log_density_grad(&q_ok_d2, &mut g_mg2, &mut sc2);
    assert_close(lp_mg2_ok, lp_post2, 1e-12, "Spd D=2 ModelGraph lp parity");
    for j in 0..3 {
        assert_close(
            g_mg2[j],
            g3[j],
            1e-12,
            &format!("Spd D=2 ModelGraph grad[{j}] parity"),
        );
    }

    let bound_d3 = BoundData::new().with_dim("D", 3);
    let (_, spd3) = compile_and_bind(spd_src, &bound_d3);
    let q_r2_d3 = [
        -0.203_034_365_727_680_74,
        -1.995_493_785_387_827_8,
        -17.196_933_828_931_5,
        -0.164_424_638_189_129_45,
        -2.408_056_003_571_252,
        0.381_830_793_870_156_6,
    ];
    assert!(
        spd3.forward_transform(&q_r2_d3).is_err(),
        "Spd D=3 forward_transform must reject indefinite rounded Σ"
    );
    let mut eval_spd3 = spd3.evaluator();
    let mut g6 = [0.0; 6];
    assert!(
        eval_spd3
            .value_grad(&q_r2_d3, &mut g6)
            .as_finite()
            .is_none(),
        "Spd D=3 compiled value_grad must reject indefinite rounded Σ"
    );
    let mg3 = spd3
        .build_model_graph(&bound_d3, "spd_guard_d3")
        .expect("ModelGraph D=3");
    let cd_mg3 = numenomics_ir::CompiledDensity::compile(&mg3.graph).expect("compile mg D=3");
    let mut sc3 = numenomics_ir::DensityScratch::default();
    let mut g_mg3 = [0.0; 6];
    let lp_mg3 = cd_mg3.log_density_grad(&q_r2_d3, &mut g_mg3, &mut sc3);
    assert!(
        !lp_mg3.is_finite(),
        "Spd D=3 ModelGraph must reject indefinite rounded Σ, got {lp_mg3}"
    );
    // Verify exact AD gradient parity on an ordinary PD point for D=3
    let q_ok_d3 = [0.2, -0.35, 0.1, 0.45, -0.25, -0.15];
    verify_grad_fd(&spd3, &q_ok_d3, "Spd D=3 PD guard AD");
    let lp_post3 = eval_spd3
        .value_grad(&q_ok_d3, &mut g6)
        .as_finite()
        .expect("finite D=3 PD");
    let lp_mg3_ok = cd_mg3.log_density_grad(&q_ok_d3, &mut g_mg3, &mut sc3);
    assert_close(lp_mg3_ok, lp_post3, 1e-12, "Spd D=3 ModelGraph lp parity");
    for j in 0..6 {
        assert_close(
            g_mg3[j],
            g6[j],
            1e-12,
            &format!("Spd D=3 ModelGraph grad[{j}] parity"),
        );
    }
}

#[test]
fn zero_sized_dims_and_empty_bound_tensors_never_panic() {
    // 1. RefInterpreter must reject K = 0 non-ZeroSum structured supports cleanly without
    //    panicking in chunks_exact(0), while ZeroSum(K = 0) matches the #377 empty-data
    //    contract across RefInterpreter, VarBijector, and CompiledDensity.
    let cases: &[(&str, &str)] = &[
        (
            "ordered",
            "model m[K]() { x: ordered[K] ~ normal(0.0, 1.0) }",
        ),
        (
            "positive_ordered",
            "model m[K]() { x: positive_ordered[K] ~ normal(0.0, 1.0) }",
        ),
        (
            "simplex",
            "model m[K]() { x: simplex[K] ~ flat()\n potential(x) += 0.0 }",
        ),
        (
            "unit_vector",
            "model m[K]() { x: unit_vector[K] ~ normal(0.0, 1.0) }",
        ),
        (
            "spd",
            "model m[K]() { x: spd[K] ~ flat()\n potential(x) += 0.0 }",
        ),
        (
            "chol_corr",
            "model m[K]() { x: chol_corr[K] ~ lkj_corr_chol(2.0) }",
        ),
        (
            "chol_cov",
            "model m[K]() { x: chol_cov[K, K] ~ flat()\n potential(x) += 0.0 }",
        ),
    ];
    for &(label, src) in cases {
        let model = compile_source(src, &ModuleRegistry::new(), None)
            .unwrap_or_else(|e| panic!("parse {label}: {e}"));
        let outcome = RefInterpreter::new(&model).eval_log_density(
            &DataEnv::new().with_dim("K", 0),
            &ParamEnv::new().with_reals("x", Vec::new()),
        );
        assert_eq!(
            outcome,
            numenomics_model::Outcome::OutsideSupport,
            "RefInterpreter must return OutsideSupport for K=0 {label}, got {outcome:?}"
        );
    }

    // ZeroSum(K = 0): 3-surface parity (`RefInterpreter`, `VarBijector`, `CompiledDensity`).
    let zs_empty_src = "model m[K]() { x: zero_sum[K] ~ normal(0.0, 1.0) }";
    let (zs_model, zs_post) = compile_and_bind(zs_empty_src, &BoundData::new().with_dim("K", 0));
    assert_eq!(zs_post.layout().total_dim, 0);
    let (zs_x, zs_lj) = zs_post.forward_transform(&[]).expect("ZeroSum K=0 fwd");
    assert_eq!(zs_x, [] as [f64; 0]);
    assert_close(zs_lj, 0.0, 1e-15, "ZeroSum K=0 log_jac");
    assert_eq!(
        zs_post.inverse_transform(&[]).expect("ZeroSum K=0 inv"),
        [] as [f64; 0]
    );
    let zs_compiled_lp = eval_finite(&zs_post, &[], "ZeroSum K=0 compiled");
    let zs_ref_lp = RefInterpreter::new(&zs_model)
        .eval_log_density(
            &DataEnv::new().with_dim("K", 0),
            &ParamEnv::new().with_reals("x", Vec::new()),
        )
        .as_finite()
        .expect("RefInterpreter must accept ZeroSum K=0");
    assert_close(zs_compiled_lp, zs_ref_lp, 1e-14, "ZeroSum K=0 parity");

    // 2. Empty vector-bounded parameter (`K = 0`) must not panic in resolve_bound_values
    let empty_bound_src = r"
model empty_bounds[K](lo: real[K]) {
    x: lower(lo)[K] ~ normal(0.0, 1.0)
}
";
    let model =
        compile_source(empty_bound_src, &ModuleRegistry::new(), None).expect("parse empty_bounds");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile empty_bounds");
    let bound = BoundData::new().with_dim("K", 0).with_reals("lo", vec![]);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind K=0 empty_bounds without panic");
    let (x, lj) = post.forward_transform(&[]).expect("fwd K=0");
    assert_eq!(x, [] as [f64; 0]);
    assert_close(lj, 0.0, 1e-15, "empty log_jac");

    let ref_empty = RefInterpreter::new(&model).eval_log_density(
        &DataEnv::new().with_dim("K", 0).with_reals("lo", vec![]),
        &ParamEnv::new().with_reals("x", vec![]),
    );
    assert!(
        ref_empty.as_finite().is_some(),
        "RefInterpreter empty_bounds finite"
    );
}

#[test]
fn large_n_static_data_bounds_resolve_in_linear_time() {
    // Regression test ensuring both vectorized `lower(lo)[N]` and plate-indexed
    // `interval(lo[n], hi[n])` avoid O(N^2) cloning at N = 2000.
    let src = r"
model large_bounds[N](lo: real[N], hi: real[N]) {
    x: lower(lo)[N] ~ normal(0.0, 2.0)
    plate n in N {
        y[n]: interval(lo[n], hi[n]) ~ normal(0.0, 2.0)
    }
}
";
    let n = 2000usize;
    #[allow(clippy::cast_precision_loss)]
    let lo: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01 - 10.0).collect();
    #[allow(clippy::cast_precision_loss)]
    let hi: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01 - 5.0).collect();
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("lo", lo.clone())
        .with_reals("hi", hi.clone());
    let (model, post) = compile_and_bind(src, &bound);
    let q = vec![0.0; 2 * n];
    let (x, log_jac) = post.forward_transform(&q).expect("large N fwd");
    for i in 0..n {
        assert_close(x[i], lo[i] + 1.0, 1e-13, "large N x[i]");
        assert_close(x[n + i], f64::midpoint(lo[i], hi[i]), 1e-13, "large N y[i]");
    }
    let ref_val = RefInterpreter::new(&model)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("N", n)
                .with_reals("lo", lo)
                .with_reals("hi", hi),
            &ParamEnv::new()
                .with_reals("x", x[0..n].to_vec())
                .with_reals("y", x[n..2 * n].to_vec()),
        )
        .as_finite()
        .expect("large N ref logp");
    let post_lp = eval_finite(&post, &q, "large N");
    assert_close(post_lp, ref_val + log_jac, 1e-9, "large N ref parity");
}

#[test]
#[allow(clippy::too_many_lines)]
fn plated_structured_supports_empty_leading_plate_parity() {
    // Plated structured supports with empty leading plate `G = 0` and valid trailing dim `K = 3`
    // (or `R = 3, C = 2` for `chol_cov`) must produce `u_len = 0`, `log_det_j = 0.0`, and agree
    // across `CompiledDensity`, `VarBijector`, and `RefInterpreter`.
    let cases: &[(&str, &str)] = &[
        (
            "plated_zero_sum",
            r"
model m[G, K]() {
    mu ~ normal(0.0, 1.0)
    plate g in G {
        x[g]: zero_sum[K] ~ normal(0.0, 1.0)
    }
}
",
        ),
        (
            "plated_ordered",
            r"
model m[G, K]() {
    mu ~ normal(0.0, 1.0)
    plate g in G {
        x[g]: ordered[K] ~ normal(0.0, 1.0)
    }
}
",
        ),
        (
            "plated_positive_ordered",
            r"
model m[G, K]() {
    mu ~ normal(0.0, 1.0)
    plate g in G {
        x[g]: positive_ordered[K] ~ normal(0.0, 1.0)
    }
}
",
        ),
        (
            "plated_simplex",
            r"
model m[G, K]() {
    mu ~ normal(0.0, 1.0)
    plate g in G {
        x[g]: simplex[K] ~ dirichlet(ones(K))
    }
}
",
        ),
        (
            "plated_unit_vector",
            r"
model m[G, K]() {
    mu ~ normal(0.0, 1.0)
    plate g in G {
        x[g]: unit_vector[K] ~ normal(0.0, 1.0)
    }
}
",
        ),
        (
            "plated_chol_corr",
            r"
model m[G, K]() {
    mu ~ normal(0.0, 1.0)
    plate g in G {
        x[g]: chol_corr[K] ~ lkj_corr_chol(2.0)
    }
}
",
        ),
        (
            "plated_spd",
            r"
model m[G, K]() {
    mu ~ normal(0.0, 1.0)
    plate g in G {
        x[g]: spd[K] ~ flat()
    }
    potential(x) += 0.0
}
",
        ),
    ];

    let bound = BoundData::new().with_dim("G", 0).with_dim("K", 3);
    let data = DataEnv::new().with_dim("G", 0).with_dim("K", 3);
    let q = [0.4_f64];
    for &(label, src) in cases {
        let (model, post) = compile_and_bind(src, &bound);
        assert_eq!(
            post.layout().total_dim,
            1,
            "{label}: only scalar `mu` should occupy unconstrained state when G=0"
        );
        let (x, lj) = post
            .forward_transform(&q)
            .unwrap_or_else(|e| panic!("{label} fwd: {e}"));
        assert_eq!(x, vec![0.4], "{label} constrained values");
        assert_close(lj, 0.0, 1e-15, &format!("{label} log_jac"));
        let u_rt = post
            .inverse_transform(&x)
            .unwrap_or_else(|e| panic!("{label} inv: {e}"));
        assert_eq!(u_rt, vec![0.4], "{label} inverse roundtrip");

        let compiled_lp = eval_finite(&post, &q, label);
        let ref_lp = RefInterpreter::new(&model)
            .eval_log_density(
                &data,
                &ParamEnv::new()
                    .with_real("mu", 0.4)
                    .with_reals("x", Vec::new()),
            )
            .as_finite()
            .unwrap_or_else(|| panic!("{label}: RefInterpreter must be finite for G=0, K=3"));
        assert_close(compiled_lp, ref_lp, 1e-12, &format!("{label} parity"));
    }

    // Rectangular `chol_cov[R, C]` under empty plate `G = 0`, `R = 3`, `C = 2`.
    let chol_cov_src = r"
model m[G, R, C]() {
    mu ~ normal(0.0, 1.0)
    plate g in G {
        x[g]: chol_cov[R, C] ~ flat()
    }
    potential(x) += 0.0
}
";
    let bound_cc = BoundData::new()
        .with_dim("G", 0)
        .with_dim("R", 3)
        .with_dim("C", 2);
    let data_cc = DataEnv::new()
        .with_dim("G", 0)
        .with_dim("R", 3)
        .with_dim("C", 2);
    let (m_cc, p_cc) = compile_and_bind(chol_cov_src, &bound_cc);
    assert_eq!(p_cc.layout().total_dim, 1);
    let (x_cc, lj_cc) = p_cc.forward_transform(&q).expect("plated_chol_cov fwd");
    assert_eq!(x_cc, vec![0.4]);
    assert_close(lj_cc, 0.0, 1e-15, "plated_chol_cov log_jac");
    assert_eq!(p_cc.inverse_transform(&x_cc).expect("inv"), vec![0.4]);
    let compiled_cc = eval_finite(&p_cc, &q, "plated_chol_cov");
    let ref_cc = RefInterpreter::new(&m_cc)
        .eval_log_density(
            &data_cc,
            &ParamEnv::new()
                .with_real("mu", 0.4)
                .with_reals("x", Vec::new()),
        )
        .as_finite()
        .expect("RefInterpreter plated_chol_cov G=0");
    assert_close(compiled_cc, ref_cc, 1e-12, "plated_chol_cov parity");
}

#[test]
fn chol_corr_and_spd_boundary_tolerances_agree_between_ref_and_bijectors() {
    // Astra P1 #3: CholCorr row length `1.00000075` (`|norm - 1| = 7.5e-7 <= 1e-6`,
    // `|norm^2 - 1| = 1.5e-6 > 1e-6`) must be accepted identically by both `RefInterpreter`
    // and `VarBijector::CholCorr` (`inverse_transform`), while `1.000002` is rejected by both.
    let cc_src = r"
model cc_tol[K]() {
    L: chol_corr[K] ~ lkj_corr_chol(2.0)
}
";
    let (m_cc, p_cc) = compile_and_bind(cc_src, &BoundData::new().with_dim("K", 2));
    let data = DataEnv::new().with_dim("K", 2);

    let s_ok = 1.000_000_75_f64;
    let l_border_ok = vec![1.0, 0.0, 0.6 * s_ok, 0.8 * s_ok];
    assert!(
        p_cc.inverse_transform(&l_border_ok).is_ok(),
        "bijector must accept CholCorr row norm 1.00000075"
    );
    assert!(
        RefInterpreter::new(&m_cc)
            .eval_log_density(&data, &ParamEnv::new().with_reals("L", l_border_ok))
            .as_finite()
            .is_some(),
        "RefInterpreter must accept CholCorr row norm 1.00000075"
    );

    let s_bad = 1.000_002_f64;
    let l_border_bad = vec![1.0, 0.0, 0.6 * s_bad, 0.8 * s_bad];
    assert!(
        p_cc.inverse_transform(&l_border_bad).is_err(),
        "bijector must reject CholCorr row norm 1.000002"
    );
    assert_eq!(
        RefInterpreter::new(&m_cc)
            .eval_log_density(&data, &ParamEnv::new().with_reals("L", l_border_bad)),
        numenomics_model::Outcome::OutsideSupport,
        "RefInterpreter must reject CholCorr row norm 1.000002"
    );

    // SPD: nearly-symmetric matrix whose symmetrized midpoint is PD (even though the raw
    // lower triangle alone has pivot < 0) must agree across `RefInterpreter` and `VarBijector::Spd`.
    let spd_src = r"
model spd_tol[K]() {
    S: spd[K] ~ flat()
    potential(S) += -0.1 * sum(S * S)
}
";
    let (m_spd, p_spd) = compile_and_bind(spd_src, &BoundData::new().with_dim("K", 2));
    let near_sym_spd = vec![1.0, 0.999_999_5, 1.000_000_4, 1.0];
    assert!(
        p_spd.inverse_transform(&near_sym_spd).is_ok(),
        "bijector must accept nearly-symmetric SPD whose midpoint is PD"
    );
    assert!(
        RefInterpreter::new(&m_spd)
            .eval_log_density(&data, &ParamEnv::new().with_reals("S", near_sym_spd))
            .as_finite()
            .is_some(),
        "RefInterpreter must accept nearly-symmetric SPD whose midpoint is PD"
    );
}
