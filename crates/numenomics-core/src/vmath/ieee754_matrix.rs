//! Exhaustive IEEE-754 edge-value matrix tests for every `vmath` kernel.
//!
//! Verifies that AVX2+FMA dispatched kernels, portable `<false>` loops, and scalar
//! `special` / `std` functions agree across the full 23-value IEEE-754 edge grid
//! (zeros, signed zeros, subnormals, extremes, infinities, and NaNs), both in mixed
//! slices and in 8-wide homogeneous SIMD blocks.

use super::*;
use crate::special;

const EDGE_GRID: [f64; 23] = [
    0.0,
    -0.0,
    1e-308,
    -1e-308,
    1e-160,
    -1e-160,
    1e-6,
    -1e-6,
    0.5,
    -0.5,
    1.0,
    -1.0,
    30.0,
    -30.0,
    40.0,
    -40.0,
    1000.0,
    -1000.0,
    1e160,
    -1e160,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
];

fn assert_ieee_close(got: f64, want: f64, rel_tol: f64, abs_tol: f64, ctx: &str) {
    if want.is_nan() {
        assert!(got.is_nan(), "{ctx}: expected NaN, got {got:e}");
        return;
    }
    assert!(!got.is_nan(), "{ctx}: unexpected NaN (expected {want:e})");
    if want.is_infinite() {
        assert_eq!(got, want, "{ctx}: infinity mismatch {got:e} vs {want:e}");
        return;
    }
    assert!(
        got.is_finite(),
        "{ctx}: unexpected non-finite {got:e} (expected {want:e})"
    );
    let diff = (got - want).abs();
    let tol = abs_tol + rel_tol * got.abs().max(want.abs());
    assert!(
        diff <= tol,
        "{ctx}: got={got:.17e} want={want:.17e} diff={diff:e} tol={tol:e}"
    );
}

fn check_unary_kernel(
    name: &str,
    fast_fn: fn(&[f64], &mut [f64]),
    port_fn: fn(&[f64], &mut [f64]),
    ref_fn: fn(f64) -> f64,
    check_signed_zero: bool,
) {
    let n = EDGE_GRID.len();
    let (mut fast, mut port) = (vec![0.0; n], vec![0.0; n]);
    fast_fn(&EDGE_GRID, &mut fast);
    port_fn(&EDGE_GRID, &mut port);

    for (i, &x) in EDGE_GRID.iter().enumerate() {
        let want = ref_fn(x);
        assert_ieee_close(
            fast[i],
            port[i],
            1e-13,
            1e-305,
            &format!("{name}[{i}] fast vs port x={x:e}"),
        );
        assert_ieee_close(
            fast[i],
            want,
            1e-12,
            1e-305,
            &format!("{name}[{i}] fast vs ref x={x:e}"),
        );
        assert_ieee_close(
            port[i],
            want,
            1e-12,
            1e-305,
            &format!("{name}[{i}] port vs ref x={x:e}"),
        );
        if check_signed_zero && want == 0.0 {
            assert_eq!(
                fast[i].is_sign_negative(),
                want.is_sign_negative(),
                "{name} signed zero fast x={x:e}"
            );
            assert_eq!(
                port[i].is_sign_negative(),
                want.is_sign_negative(),
                "{name} signed zero port x={x:e}"
            );
        }

        // Replicate 8x to force AVX2 2x4 vector path on every individual edge value.
        let blk = [x; 8];
        let (mut f8, mut p8) = ([0.0; 8], [0.0; 8]);
        fast_fn(&blk, &mut f8);
        port_fn(&blk, &mut p8);
        for lane in 0..8 {
            assert_ieee_close(
                f8[lane],
                p8[lane],
                1e-13,
                1e-305,
                &format!("{name} 8x[{lane}] fast vs port x={x:e}"),
            );
            assert_ieee_close(
                f8[lane],
                want,
                1e-12,
                1e-305,
                &format!("{name} 8x[{lane}] fast vs ref x={x:e}"),
            );
            if check_signed_zero && want == 0.0 {
                assert_eq!(
                    f8[lane].is_sign_negative(),
                    want.is_sign_negative(),
                    "{name} 8x signed zero x={x:e}"
                );
            }
        }
    }
}

#[test]
fn unary_vmath_portable_vs_avx2_and_special_edge_matrix() {
    check_unary_kernel("exp", exp, exp_loop::<false>, f64::exp, false);
    check_unary_kernel("ln", ln, ln_loop::<false>, f64::ln, false);
    check_unary_kernel("tanh", tanh, tanh_loop::<false>, f64::tanh, true);
    check_unary_kernel("erfc", erfc, erfc_loop::<false>, special::erfc, false);
    check_unary_kernel("erf", erf, erf_loop::<false>, special::erf, true);
    check_unary_kernel(
        "normal_lcdf",
        normal_lcdf,
        normal_lcdf_loop::<false>,
        special::normal_lcdf,
        false,
    );
    check_unary_kernel(
        "normal_lccdf",
        normal_lccdf,
        normal_lccdf_loop::<false>,
        special::normal_lccdf,
        false,
    );
}

fn check_val_deriv_kernel(
    name: &str,
    fast_fn: fn(&[f64], &mut [f64], &mut [f64]),
    port_fn: fn(&[f64], &mut [f64], &mut [f64]),
    ref_fn: fn(f64) -> (f64, f64),
) {
    let n = EDGE_GRID.len();
    let (mut fo, mut fd, mut po, mut pd) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    fast_fn(&EDGE_GRID, &mut fo, &mut fd);
    port_fn(&EDGE_GRID, &mut po, &mut pd);
    for (i, &x) in EDGE_GRID.iter().enumerate() {
        let (want_o, want_d) = ref_fn(x);
        assert_ieee_close(fo[i], po[i], 1e-13, 1e-305, &format!("{name} v f/p {x:e}"));
        assert_ieee_close(fd[i], pd[i], 1e-13, 1e-305, &format!("{name} d f/p {x:e}"));
        assert_ieee_close(fo[i], want_o, 1e-12, 1e-305, &format!("{name} v ref {x:e}"));
        assert_ieee_close(fd[i], want_d, 1e-12, 1e-305, &format!("{name} d ref {x:e}"));
    }
}

#[test]
fn unary_value_deriv_vmath_portable_vs_avx2_edge_matrix() {
    check_val_deriv_kernel("sigmoid", sigmoid, sigmoid_loop::<false>, |x| {
        let e = (-x.abs()).exp();
        let inv = 1.0 / (1.0 + e);
        (special::sigmoid(x), e * inv * inv)
    });
    check_val_deriv_kernel(
        "softplus",
        softplus,
        softplus_loop::<false>,
        special::softplus_and_sigmoid,
    );
    check_val_deriv_kernel(
        "exp_neg_abs_and_ln1p",
        exp_neg_abs_and_ln1p,
        exp_neg_abs_and_ln1p_loop::<false>,
        |x| {
            let e = (-x.abs()).exp();
            (e, e.ln_1p())
        },
    );
}

fn check_vjp_pair_kernel(
    name: &str,
    fast_fn: fn(&mut [f64], &[f64], &[f64]),
    port_fn: fn(&mut [f64], &[f64], &[f64]),
    g: &[f64],
    arg: &[f64],
) {
    let n = g.len();
    let (mut df, mut dp) = (vec![0.0; n], vec![0.0; n]);
    fast_fn(&mut df, g, arg);
    port_fn(&mut dp, g, arg);
    for i in 0..n {
        assert_ieee_close(
            df[i],
            dp[i],
            1e-13,
            1e-305,
            &format!("{name}[{i}] g={:e} arg={:e}", g[i], arg[i]),
        );
    }
}

#[test]
fn unary_grad_vmath_portable_vs_avx2_edge_matrix() {
    let mut g_all = Vec::with_capacity(EDGE_GRID.len() * EDGE_GRID.len());
    let mut x_all = Vec::with_capacity(EDGE_GRID.len() * EDGE_GRID.len());
    for &g in &EDGE_GRID {
        for &x in &EDGE_GRID {
            g_all.push(g);
            x_all.push(x);
        }
    }
    let n = g_all.len();
    let tanh_out: Vec<f64> = x_all.iter().map(|&x| x.tanh()).collect();
    let recip_out: Vec<f64> = x_all.iter().map(|&x| 1.0 / x).collect();
    let sqrt_out: Vec<f64> = x_all.iter().map(|&x| x.sqrt()).collect();
    let mut lcdf_out = vec![0.0; n];
    let mut upper_tail_out = vec![0.0; n];
    normal_lcdf(&x_all, &mut lcdf_out);
    normal_lccdf(&x_all, &mut upper_tail_out);

    check_vjp_pair_kernel(
        "add_tanh_grad",
        add_tanh_grad,
        add_tanh_grad_loop::<false>,
        &g_all,
        &tanh_out,
    );
    check_vjp_pair_kernel(
        "add_square_grad",
        add_square_grad,
        add_square_grad_loop::<false>,
        &g_all,
        &x_all,
    );
    check_vjp_pair_kernel(
        "add_ln_grad",
        add_ln_grad,
        add_ln_grad_loop::<false>,
        &g_all,
        &x_all,
    );
    check_vjp_pair_kernel(
        "add_recip_grad",
        add_recip_grad,
        add_recip_grad_loop::<false>,
        &g_all,
        &recip_out,
    );
    check_vjp_pair_kernel(
        "add_sqrt_grad",
        add_sqrt_grad,
        add_sqrt_grad_loop::<false>,
        &g_all,
        &sqrt_out,
    );
    check_vjp_pair_kernel(
        "add_erf_grad",
        add_erf_grad,
        add_erf_grad_loop::<false>,
        &g_all,
        &x_all,
    );
    check_vjp_pair_kernel(
        "add_abs_grad",
        add_abs_grad,
        add_abs_grad_loop::<false>,
        &g_all,
        &x_all,
    );

    let (mut df, mut dp) = (vec![0.0; n], vec![0.0; n]);
    add_normal_lcdf_grad(&mut df, &g_all, &x_all, &lcdf_out);
    add_normal_lcdf_grad_loop::<false>(&mut dp, &g_all, &x_all, &lcdf_out);
    for i in 0..n {
        assert_ieee_close(
            df[i],
            dp[i],
            1e-13,
            1e-305,
            &format!(
                "add_normal_lcdf_grad[{i}] g={:e} x={:e}",
                g_all[i], x_all[i]
            ),
        );
    }

    df.fill(0.0);
    dp.fill(0.0);
    add_normal_lccdf_grad(&mut df, &g_all, &x_all, &upper_tail_out);
    add_normal_lccdf_grad_loop::<false>(&mut dp, &g_all, &x_all, &upper_tail_out);
    for i in 0..n {
        assert_ieee_close(
            df[i],
            dp[i],
            1e-13,
            1e-305,
            &format!(
                "add_normal_lccdf_grad[{i}] g={:e} x={:e}",
                g_all[i], x_all[i]
            ),
        );
    }
}

#[test]
fn binary_vmath_portable_vs_avx2_edge_matrix() {
    let mut a_all = Vec::with_capacity(EDGE_GRID.len() * EDGE_GRID.len());
    let mut b_all = Vec::with_capacity(EDGE_GRID.len() * EDGE_GRID.len());
    for &a in &EDGE_GRID {
        for &b in &EDGE_GRID {
            a_all.push(a);
            b_all.push(b);
        }
    }
    let n = a_all.len();

    // log_add_exp
    let (mut fo, mut fda, mut fdb) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut po, mut pda, mut pdb) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    log_add_exp(&a_all, &b_all, &mut fo, &mut fda, &mut fdb);
    log_add_exp_loop::<false>(&a_all, &b_all, &mut po, &mut pda, &mut pdb);
    for i in 0..n {
        let (a, b) = (a_all[i], b_all[i]);
        let want = special::log_add_exp(a, b);
        assert_ieee_close(
            fo[i],
            po[i],
            1e-13,
            1e-305,
            &format!("lae val f/p ({a:e},{b:e})"),
        );
        assert_ieee_close(
            fo[i],
            want,
            1e-12,
            1e-305,
            &format!("lae val ref ({a:e},{b:e})"),
        );
        assert_ieee_close(
            fda[i],
            pda[i],
            1e-13,
            1e-305,
            &format!("lae da f/p ({a:e},{b:e})"),
        );
        assert_ieee_close(
            fdb[i],
            pdb[i],
            1e-13,
            1e-305,
            &format!("lae db f/p ({a:e},{b:e})"),
        );
    }

    // hypot + hypot_grad (mixed slice + 8x homogeneous blocks)
    let (mut hf, mut hp) = (vec![0.0; n], vec![0.0; n]);
    hypot(&a_all, &b_all, &mut hf);
    hypot_loop::<false>(&a_all, &b_all, &mut hp);
    let g_ones = vec![1.0; n];
    let (mut fga, mut fgb, mut pga, mut pgb) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    hypot_grad(&a_all, &b_all, &hf, &g_ones, &mut fga, &mut fgb);
    hypot_grad_loop::<false>(&a_all, &b_all, &hp, &g_ones, &mut pga, &mut pgb);
    for i in 0..n {
        let (a, b) = (a_all[i], b_all[i]);
        let want = a.hypot(b);
        assert_ieee_close(
            hf[i],
            hp[i],
            1e-13,
            1e-305,
            &format!("hypot f/p ({a:e},{b:e})"),
        );
        assert_ieee_close(
            hf[i],
            want,
            1e-13,
            1e-305,
            &format!("hypot ref ({a:e},{b:e})"),
        );
        assert_ieee_close(
            fga[i],
            pga[i],
            1e-13,
            1e-305,
            &format!("hypot_grad a ({a:e},{b:e})"),
        );
        assert_ieee_close(
            fgb[i],
            pgb[i],
            1e-13,
            1e-305,
            &format!("hypot_grad b ({a:e},{b:e})"),
        );
        let (mut h8f, mut h8p) = ([0.0; 8], [0.0; 8]);
        hypot(&[a; 8], &[b; 8], &mut h8f);
        hypot_loop::<false>(&[a; 8], &[b; 8], &mut h8p);
        assert_ieee_close(
            h8f[0],
            h8p[0],
            1e-13,
            1e-305,
            &format!("hypot 8x ({a:e},{b:e})"),
        );
    }
}

#[test]
fn log_sum_exp_cols_portable_vs_avx2_edge_matrix() {
    let rows = EDGE_GRID.len() * EDGE_GRID.len();
    for cols in [2_usize, 3] {
        let mut x = vec![0.0; rows * cols];
        let mut r = 0;
        for &a in &EDGE_GRID {
            for &b in &EDGE_GRID {
                x[r] = a;
                x[rows + r] = b;
                if cols == 3 {
                    x[2 * rows + r] = EDGE_GRID[(r * 7) % EDGE_GRID.len()];
                }
                r += 1;
            }
        }
        let (mut fo, mut fsm) = (vec![0.0; rows], vec![0.0; rows * cols]);
        let (mut po, mut psm) = (vec![0.0; rows], vec![0.0; rows * cols]);
        log_sum_exp_cols(rows, cols, &x, &mut fo, &mut fsm);
        log_sum_exp_cols_scalar(rows, cols, &x, &mut po, &mut psm);

        for row in 0..rows {
            let row_vals: Vec<f64> = (0..cols).map(|j| x[j * rows + row]).collect();
            let want = special::log_sum_exp(&row_vals);
            assert_ieee_close(
                fo[row],
                po[row],
                1e-12,
                1e-305,
                &format!("lse_cols({cols}) row={row} vals={row_vals:?} f/p"),
            );
            assert_ieee_close(
                fo[row],
                want,
                1e-12,
                1e-14,
                &format!("lse_cols({cols}) row={row} vals={row_vals:?} ref"),
            );
            for j in 0..cols {
                assert_ieee_close(
                    fsm[j * rows + row],
                    psm[j * rows + row],
                    1e-12,
                    1e-305,
                    &format!("lse_cols({cols}) softmax[{row},{j}] vals={row_vals:?}"),
                );
            }
        }
    }
}
