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

/// `CMP-03`: NaN-propagating `fmax_nan` / `fmin_nan` never swallow NaN and obey signed-zero ties.
#[test]
fn cmp03_fmax_fmin_nan_propagation_and_signed_zeros() {
    let vals = [
        f64::NEG_INFINITY,
        -1e100,
        -1.0,
        -0.0,
        0.0,
        1.0,
        1e100,
        f64::INFINITY,
        f64::NAN,
    ];
    for &a in &vals {
        for &b in &vals {
            let max_ab = special::fmax_nan(a, b);
            let min_ab = special::fmin_nan(a, b);
            let max_ba = special::fmax_nan(b, a);
            let min_ba = special::fmin_nan(b, a);
            if a.is_nan() || b.is_nan() {
                assert!(
                    max_ab.is_nan(),
                    "fmax_nan({a}, {b}) swallowed NaN: {max_ab}"
                );
                assert!(
                    min_ab.is_nan(),
                    "fmin_nan({a}, {b}) swallowed NaN: {min_ab}"
                );
                assert!(max_ba.is_nan());
                assert!(min_ba.is_nan());
            } else {
                assert_eq!(max_ab.to_bits(), max_ba.to_bits(), "fmax_nan commutativity");
                assert_eq!(min_ab.to_bits(), min_ba.to_bits(), "fmin_nan commutativity");
                assert!(max_ab >= a && max_ab >= b);
                assert!(min_ab <= a && min_ab <= b);
            }
        }
    }
    assert!(special::fmax_nan(-0.0, 0.0).is_sign_positive());
    assert!(special::fmax_nan(0.0, -0.0).is_sign_positive());
    assert!(special::fmin_nan(-0.0, 0.0).is_sign_negative());
    assert!(special::fmin_nan(0.0, -0.0).is_sign_negative());
}

/// `EXC-01`: NaN inputs to VJP helpers (`hypot_grad`, `add_abs_grad`, `add_sqrt_grad`) and
/// `log_sum_exp_cols` (with NaN at every row/col offset, including alongside `±inf`) must never
/// be silently swallowed.
#[test]
fn exc01_nan_propagation_in_vjp_and_lse_kernels() {
    // hypot_grad at (NaN, 0.0) and (0.0, NaN) previously swallowed NaN via bare f64::max!
    for (a, b) in [
        (f64::NAN, 0.0),
        (0.0, f64::NAN),
        (f64::NAN, f64::NAN),
        (f64::NAN, 1e-200),
        (1e-200, f64::NAN),
        (f64::INFINITY, 0.0),
        (0.0, f64::NEG_INFINITY),
    ] {
        let mut out = [0.0];
        hypot(&[a], &[b], &mut out);
        let (mut ga, mut gb) = ([0.0], [0.0]);
        hypot_grad(&[a], &[b], &out, &[1.0], &mut ga, &mut gb);
        assert!(
            ga[0].is_nan() && gb[0].is_nan(),
            "hypot_grad({a}, {b}) swallowed NaN/inf: ga={} gb={}",
            ga[0],
            gb[0]
        );
    }

    // add_abs_grad must propagate NaN when x is NaN (regardless of g).
    for g in [1.0, -2.5, 0.0, f64::NAN] {
        let mut dst = [0.0];
        add_abs_grad(&mut dst, &[g], &[f64::NAN]);
        assert!(
            dst[0].is_nan(),
            "add_abs_grad(g={g}, x=NaN) swallowed NaN: {}",
            dst[0]
        );
    }

    // add_sqrt_grad must propagate NaN when g is NaN even if sqrt(x) == 0.0.
    let mut dst = [0.0];
    add_sqrt_grad(&mut dst, &[f64::NAN], &[0.0]);
    assert!(
        dst[0].is_nan(),
        "add_sqrt_grad(g=NaN, out=0.0) swallowed NaN: {}",
        dst[0]
    );

    // log_sum_exp_cols: NaN at every row index 0..17 and every col 0..4 (including with +inf/-inf).
    let rows = 17;
    let cols = 4;
    for nan_row in 0..rows {
        for nan_col in 0..cols {
            let mut x = vec![0.5; rows * cols];
            for r in 0..rows {
                x[r] = 1.0;
                x[rows + r] = f64::NEG_INFINITY;
                x[2 * rows + r] = -0.25;
                x[3 * rows + r] = if r == nan_row { f64::INFINITY } else { 0.75 };
            }
            x[nan_col * rows + nan_row] = f64::NAN;
            let mut out = vec![0.0; rows];
            let mut sm = vec![0.0; rows * cols];
            log_sum_exp_cols(rows, cols, &x, &mut out, &mut sm);
            assert!(
                out[nan_row].is_nan(),
                "lse_cols({nan_row},{nan_col}) swallowed NaN: {}",
                out[nan_row]
            );
            for c in 0..cols {
                assert!(
                    sm[c * rows + nan_row].is_nan(),
                    "lse_cols softmax({nan_row},{c}) swallowed NaN"
                );
            }
        }
    }
}

/// `ORD-02`: SIMD lane parity & reduction determinism — every dispatched kernel must produce
/// bit-identical outputs regardless of slice length (`1..=25`) or lane alignment (`0..8`), and
/// `sum_product` must preserve exact commutativity, sign equivariance, and NaN propagation.
#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn ord02_simd_lane_parity_and_reduction_determinism() {
    let probes: [f64; 12] = [
        -15.0, -4.5, -1.25, -0.37, -1e-6, 0.0, 1e-6, 0.37, 1.25, 4.5, 15.0, 0.73,
    ];
    let probes_pos: [f64; 12] = [
        1e-20, 1e-6, 0.1, 0.5, 0.707, 1.0, 1.414, 2.5, 10.0, 1e6, 1e20, 3.25,
    ];

    let check_unary_lane_parity = |name: &str, f: fn(&[f64], &mut [f64]), vals: &[f64]| {
        let mut ref_out = Vec::with_capacity(vals.len());
        for &v in vals {
            let mut o = [0.0];
            f(&[v], &mut o);
            ref_out.push(o[0]);
        }
        // Check every length 1..=25 and shifted placement across SIMD vector boundaries.
        for len in 1..=25_usize {
            for shift in 0..8_usize {
                let mut inp = vec![0.0; len];
                for i in 0..len {
                    inp[i] = vals[(i + shift) % vals.len()];
                }
                let mut out = vec![0.0; len];
                f(&inp, &mut out);
                for i in 0..len {
                    let want = ref_out[(i + shift) % vals.len()];
                    assert_eq!(
                        out[i].to_bits(),
                        want.to_bits(),
                        "ORD-02 {name} lane divergence len={len} shift={shift} idx={i}: got={:.17e} want={:.17e}",
                        out[i],
                        want
                    );
                }
            }
        }
    };

    check_unary_lane_parity("exp", exp, &probes);
    check_unary_lane_parity("ln", ln, &probes_pos);
    check_unary_lane_parity("tanh", tanh, &probes);
    check_unary_lane_parity("erfc", erfc, &probes);
    check_unary_lane_parity("erf", erf, &probes);
    check_unary_lane_parity("normal_lcdf", normal_lcdf, &probes);
    check_unary_lane_parity("normal_lccdf", normal_lccdf, &probes);

    // Binary hypot lane parity across lengths 1..=25.
    let mut hypot_ref = Vec::with_capacity(probes.len());
    for (&a, &b) in probes.iter().zip(&probes_pos) {
        let mut o = [0.0];
        hypot(&[a], &[b], &mut o);
        hypot_ref.push(o[0]);
    }
    for len in 1..=25_usize {
        let a: Vec<f64> = (0..len).map(|i| probes[i % probes.len()]).collect();
        let b: Vec<f64> = (0..len).map(|i| probes_pos[i % probes_pos.len()]).collect();
        let mut out = vec![0.0; len];
        hypot(&a, &b, &mut out);
        for i in 0..len {
            let want = hypot_ref[i % hypot_ref.len()];
            assert_eq!(
                out[i].to_bits(),
                want.to_bits(),
                "ORD-02 hypot lane divergence len={len} idx={i}"
            );
        }
    }

    // Column-major log_sum_exp_cols row-position invariance across 1..=25 rows.
    let sample_row = [-3.2_f64, 0.7, 2.4, -0.5, 1.1];
    let cols = sample_row.len();
    let mut ref_lse = [0.0];
    let mut ref_sm = vec![0.0; cols];
    log_sum_exp_cols(1, cols, &sample_row, &mut ref_lse, &mut ref_sm);
    for rows in 1..=25_usize {
        let mut x = vec![0.0; rows * cols];
        for r in 0..rows {
            for j in 0..cols {
                x[j * rows + r] = sample_row[j];
            }
        }
        let mut out = vec![0.0; rows];
        let mut sm = vec![0.0; rows * cols];
        log_sum_exp_cols(rows, cols, &x, &mut out, &mut sm);
        for r in 0..rows {
            assert_eq!(
                out[r].to_bits(),
                ref_lse[0].to_bits(),
                "ORD-02 log_sum_exp_cols row divergence rows={rows} r={r}"
            );
            for j in 0..cols {
                assert_eq!(
                    sm[j * rows + r].to_bits(),
                    ref_sm[j].to_bits(),
                    "ORD-02 log_sum_exp_cols softmax divergence rows={rows} r={r} j={j}"
                );
            }
        }
    }

    // Reduction order determinism for sum_product (Slice & Same) across lengths 0..=37.
    for n in 0..=37_usize {
        let a: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.73 - 4.1).sin()).collect();
        let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 1.17 + 0.3).cos()).collect();
        let neg_a: Vec<f64> = a.iter().map(|&v| -v).collect();

        let ab = sum_product(&a, Operand::Slice(&b));
        let ba = sum_product(&b, Operand::Slice(&a));
        let neg_ab = sum_product(&neg_a, Operand::Slice(&b));
        assert_eq!(ab.to_bits(), ba.to_bits(), "ORD-02 dot commutativity n={n}");
        if ab != 0.0 {
            assert_eq!(
                neg_ab.to_bits(),
                (-ab).to_bits(),
                "ORD-02 dot sign equivariance n={n}"
            );
        }

        let sk = sum_product(&a, Operand::Same(2.75));
        let neg_sk = sum_product(&neg_a, Operand::Same(2.75));
        if sk != 0.0 {
            assert_eq!(
                neg_sk.to_bits(),
                (-sk).to_bits(),
                "ORD-02 sum_product Same sign equivariance n={n}"
            );
        }

        // NaN at any index must propagate through both reduction paths.
        for bad in 0..n {
            let mut a_nan = a.clone();
            a_nan[bad] = f64::NAN;
            assert!(sum_product(&a_nan, Operand::Slice(&b)).is_nan());
            assert!(sum_product(&a_nan, Operand::Same(2.75)).is_nan());
        }
    }

    // Dense 0-ULP bit-for-bit SIMD vs 1-element scalar sweep across 16,384 points covering
    // the full `normal_lcdf_avx2` fast-path domain `[-6, 6]`, deep tails, and `ln_avx2`
    // mantissa/exponent sweep (catches any FMA vs unfused divergence such as `ln_reduced_vec`).
    let dense_n: usize = 16_384;
    let dense_real: Vec<f64> = (0..dense_n)
        .map(|i| {
            let t = (i as f64) / ((dense_n - 1) as f64);
            // First half densely covers `[-6.0, 6.0]` (including `normal_lcdf_avx2` `|x| < 5.656`
            // fast path); second half covers wide tails `[-40.0, 40.0]`.
            if i < dense_n / 2 {
                -6.0 + 12.0 * (2.0 * t)
            } else {
                -40.0 + 80.0 * (2.0 * t - 1.0)
            }
        })
        .collect();
    let dense_pos: Vec<f64> = (0..dense_n)
        .map(|i| {
            let t = (i as f64) / ((dense_n - 1) as f64);
            // Sweep across multiple octaves around `[sqrt(1/2), sqrt(2)]` and wide exponents.
            if i < dense_n / 2 {
                0.25 + 3.5 * (2.0 * t)
            } else {
                2.0_f64.powf(-200.0 + 400.0 * (2.0 * t - 1.0))
            }
        })
        .collect();

    for (name, f, xs) in [
        ("exp", exp as fn(&[f64], &mut [f64]), &dense_real),
        ("tanh", tanh as fn(&[f64], &mut [f64]), &dense_real),
        ("erf", erf as fn(&[f64], &mut [f64]), &dense_real),
        ("erfc", erfc as fn(&[f64], &mut [f64]), &dense_real),
        (
            "normal_lcdf",
            normal_lcdf as fn(&[f64], &mut [f64]),
            &dense_real,
        ),
        (
            "normal_lccdf",
            normal_lccdf as fn(&[f64], &mut [f64]),
            &dense_real,
        ),
        ("ln", ln as fn(&[f64], &mut [f64]), &dense_pos),
    ] {
        let mut batched = vec![0.0; xs.len()];
        f(xs, &mut batched);
        for (i, (&x, &got)) in xs.iter().zip(&batched).enumerate() {
            let mut single = [0.0];
            f(&[x], &mut single);
            assert_eq!(
                got.to_bits(),
                single[0].to_bits(),
                "ORD-02 dense 0-ULP parity failed for {name}[{i}] x={x:.17e}: batched={got:.17e} single={:.17e}",
                single[0]
            );
        }
    }
}
