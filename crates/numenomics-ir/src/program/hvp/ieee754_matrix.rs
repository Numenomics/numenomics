//! Exhaustive IEEE-754 edge-value matrix tests across `vmath`, scalar IR (`expr.rs`),
//! and forward-over-reverse HVP (`hvp.rs` + `CompiledDensity::log_density_hvp`).

use super::{bin_derivs_1_2, un_derivs_1_2};
use crate::compiled_density::{CompiledDensity, DensityScratch};
use crate::density_builder::NativeDensityBuilder;
use crate::graph::expr::{apply_bin, apply_un, bin_derivatives, un_derivative};
use crate::graph::{BinOp, Expr, FactorKind, UnOp};
use numenomics_core::vmath;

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

const ALL_UNOPS: [UnOp; 28] = [
    UnOp::Neg,
    UnOp::Abs,
    UnOp::Exp,
    UnOp::Ln,
    UnOp::Sqrt,
    UnOp::Square,
    UnOp::Recip,
    UnOp::Sin,
    UnOp::Cos,
    UnOp::Atan,
    UnOp::Ln1p,
    UnOp::Log1pSq,
    UnOp::Expm1,
    UnOp::Softplus,
    UnOp::Sigmoid,
    UnOp::LogSigmoid,
    UnOp::Erf,
    UnOp::NormalLcdf,
    UnOp::NormalLccdf,
    UnOp::Lgamma,
    UnOp::PowI(-2),
    UnOp::PowI(-1),
    UnOp::PowI(0),
    UnOp::PowI(1),
    UnOp::PowI(2),
    UnOp::PowI(3),
    UnOp::PowI(4),
    UnOp::AssertPosFinite,
];

const ALL_BINOPS: [BinOp; 9] = [
    BinOp::Add,
    BinOp::Sub,
    BinOp::Mul,
    BinOp::Div,
    BinOp::LogAddExp,
    BinOp::LogDiffExp,
    BinOp::Max,
    BinOp::Min,
    BinOp::Log1pSqDiv,
];

fn assert_ieee_match(got: f64, want: f64, rel_tol: f64, abs_tol: f64, ctx: &str) {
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

#[test]
fn vmath_matches_scalar_ir_values_and_derivatives_across_edge_grid() {
    let n = EDGE_GRID.len();
    let ones = vec![1.0; n];

    // Exp
    let mut out = vec![0.0; n];
    vmath::exp(&EDGE_GRID, &mut out);
    for (i, &x) in EDGE_GRID.iter().enumerate() {
        assert_ieee_match(
            out[i],
            apply_un(UnOp::Exp, &x),
            1e-12,
            1e-305,
            &format!("Exp x={x:e}"),
        );
    }

    // Ln + grad
    vmath::ln(&EDGE_GRID, &mut out);
    let mut grad = vec![0.0; n];
    vmath::add_ln_grad(&mut grad, &ones, &EDGE_GRID);
    for (i, &x) in EDGE_GRID.iter().enumerate() {
        let vi = apply_un(UnOp::Ln, &x);
        assert_ieee_match(out[i], vi, 1e-12, 1e-305, &format!("Ln val x={x:e}"));
        assert_ieee_match(
            grad[i],
            un_derivative(UnOp::Ln, x, vi),
            1e-12,
            1e-305,
            &format!("Ln grad x={x:e}"),
        );
    }

    // Sigmoid + Softplus
    let mut deriv = vec![0.0; n];
    vmath::sigmoid(&EDGE_GRID, &mut out, &mut deriv);
    for (i, &x) in EDGE_GRID.iter().enumerate() {
        let vi = apply_un(UnOp::Sigmoid, &x);
        assert_ieee_match(out[i], vi, 1e-12, 1e-305, &format!("Sigmoid val x={x:e}"));
        assert_ieee_match(
            deriv[i],
            un_derivative(UnOp::Sigmoid, x, vi),
            1e-12,
            1e-305,
            &format!("Sigmoid grad x={x:e}"),
        );
    }

    vmath::softplus(&EDGE_GRID, &mut out, &mut deriv);
    for (i, &x) in EDGE_GRID.iter().enumerate() {
        let vi = apply_un(UnOp::Softplus, &x);
        assert_ieee_match(out[i], vi, 1e-12, 1e-305, &format!("Softplus val x={x:e}"));
        assert_ieee_match(
            deriv[i],
            un_derivative(UnOp::Softplus, x, vi),
            1e-12,
            1e-305,
            &format!("Softplus grad x={x:e}"),
        );
    }

    // Erf + NormalLcdf + NormalLccdf + Abs + Square + Recip + Sqrt
    vmath::erf(&EDGE_GRID, &mut out);
    grad.fill(0.0);
    vmath::add_erf_grad(&mut grad, &ones, &EDGE_GRID);
    for (i, &x) in EDGE_GRID.iter().enumerate() {
        let vi = apply_un(UnOp::Erf, &x);
        assert_ieee_match(out[i], vi, 1e-12, 1e-305, &format!("Erf val x={x:e}"));
        assert_ieee_match(
            grad[i],
            un_derivative(UnOp::Erf, x, vi),
            1e-12,
            1e-305,
            &format!("Erf grad x={x:e}"),
        );
    }

    vmath::normal_lcdf(&EDGE_GRID, &mut out);
    grad.fill(0.0);
    vmath::add_normal_lcdf_grad(&mut grad, &ones, &EDGE_GRID, &out);
    for (i, &x) in EDGE_GRID.iter().enumerate() {
        let vi = apply_un(UnOp::NormalLcdf, &x);
        assert_ieee_match(
            out[i],
            vi,
            1e-12,
            1e-305,
            &format!("NormalLcdf val x={x:e}"),
        );
        assert_ieee_match(
            grad[i],
            un_derivative(UnOp::NormalLcdf, x, vi),
            1e-11,
            1e-305,
            &format!("NormalLcdf grad x={x:e}"),
        );
    }

    vmath::normal_lccdf(&EDGE_GRID, &mut out);
    grad.fill(0.0);
    vmath::add_normal_lccdf_grad(&mut grad, &ones, &EDGE_GRID, &out);
    for (i, &x) in EDGE_GRID.iter().enumerate() {
        let vi = apply_un(UnOp::NormalLccdf, &x);
        assert_ieee_match(
            out[i],
            vi,
            1e-12,
            1e-305,
            &format!("NormalLccdf val x={x:e}"),
        );
        assert_ieee_match(
            grad[i],
            un_derivative(UnOp::NormalLccdf, x, vi),
            1e-11,
            1e-305,
            &format!("NormalLccdf grad x={x:e}"),
        );
    }

    // Abs, Square, Recip, Sqrt grad helpers vs un_derivative
    let recip_v: Vec<f64> = EDGE_GRID
        .iter()
        .map(|&x| apply_un(UnOp::Recip, &x))
        .collect();
    let sqrt_v: Vec<f64> = EDGE_GRID
        .iter()
        .map(|&x| apply_un(UnOp::Sqrt, &x))
        .collect();
    for (name, op, f, arg) in [
        (
            "Abs",
            UnOp::Abs,
            vmath::add_abs_grad as fn(&mut [f64], &[f64], &[f64]),
            EDGE_GRID.as_slice(),
        ),
        (
            "Square",
            UnOp::Square,
            vmath::add_square_grad as fn(&mut [f64], &[f64], &[f64]),
            EDGE_GRID.as_slice(),
        ),
        (
            "Recip",
            UnOp::Recip,
            vmath::add_recip_grad as fn(&mut [f64], &[f64], &[f64]),
            recip_v.as_slice(),
        ),
        (
            "Sqrt",
            UnOp::Sqrt,
            vmath::add_sqrt_grad as fn(&mut [f64], &[f64], &[f64]),
            sqrt_v.as_slice(),
        ),
    ] {
        grad.fill(0.0);
        f(&mut grad, &ones, arg);
        for (i, &x) in EDGE_GRID.iter().enumerate() {
            let vi = apply_un(op, &x);
            assert_ieee_match(
                grad[i],
                un_derivative(op, x, vi),
                1e-12,
                1e-305,
                &format!("{name} grad x={x:e}"),
            );
        }
    }

    // LogAddExp across all 23 x 23 pairs
    let mut a_all = Vec::with_capacity(n * n);
    let mut b_all = Vec::with_capacity(n * n);
    for &a in &EDGE_GRID {
        for &b in &EDGE_GRID {
            a_all.push(a);
            b_all.push(b);
        }
    }
    let m = a_all.len();
    let (mut vo, mut da, mut db) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    vmath::log_add_exp(&a_all, &b_all, &mut vo, &mut da, &mut db);
    for i in 0..m {
        let (a, b) = (a_all[i], b_all[i]);
        let s_val = apply_bin(BinOp::LogAddExp, a, b);
        let (s_da, s_db) = bin_derivatives(BinOp::LogAddExp, a, b);
        assert_ieee_match(
            vo[i],
            s_val,
            1e-12,
            1e-305,
            &format!("LogAddExp val ({a:e},{b:e})"),
        );
        assert_ieee_match(
            da[i],
            s_da,
            1e-12,
            1e-305,
            &format!("LogAddExp da ({a:e},{b:e})"),
        );
        assert_ieee_match(
            db[i],
            s_db,
            1e-12,
            1e-305,
            &format!("LogAddExp db ({a:e},{b:e})"),
        );
    }
}

#[test]
fn hvp_first_derivs_match_scalar_ir_across_all_edge_values() {
    for op in ALL_UNOPS {
        for &x in &EDGE_GRID {
            let vi = apply_un(op, &x);
            let want = un_derivative(op, x, vi);
            let (got, _) = un_derivs_1_2(op, x, vi);
            assert_ieee_match(
                got,
                want,
                1e-12,
                1e-305,
                &format!("un_derivs_1_2 {op:?} x={x:e}"),
            );
        }
    }
    for op in ALL_BINOPS {
        for &a in &EDGE_GRID {
            for &b in &EDGE_GRID {
                let (wa, wb) = bin_derivatives(op, a, b);
                let (ga, gb, _, _, _) = bin_derivs_1_2(op, a, b);
                assert_ieee_match(
                    ga,
                    wa,
                    1e-12,
                    1e-305,
                    &format!("bin_derivs_1_2 {op:?} da ({a:e},{b:e})"),
                );
                assert_ieee_match(
                    gb,
                    wb,
                    1e-12,
                    1e-305,
                    &format!("bin_derivs_1_2 {op:?} db ({a:e},{b:e})"),
                );
            }
        }
    }
}

fn is_smooth_unop_point(op: UnOp, x: f64) -> bool {
    if !x.is_finite() {
        return false;
    }
    match op {
        UnOp::Ln | UnOp::Sqrt | UnOp::Lgamma | UnOp::AssertPosFinite => x > 0.0,
        UnOp::Abs | UnOp::Recip | UnOp::PowI(-2 | -1) => x != 0.0,
        UnOp::Ln1p => x > -1.0,
        _ => true,
    }
}

fn compiled_unop(op: UnOp) -> CompiledDensity {
    let mut b = NativeDensityBuilder::over_reals(1);
    b.add_factor(&FactorKind::Expression, &[Expr::slot(0).apply(op)])
        .expect("add_factor");
    b.finish().expect("finish")
}

#[test]
fn hvp_unop_second_derivs_match_fd_across_smooth_edge_grid() {
    let mut sc = DensityScratch::default();
    for op in ALL_UNOPS {
        let density = compiled_unop(op);
        assert!(density.supports_hvp(), "{op:?} must support HVP");
        for &x in &EDGE_GRID {
            if !is_smooth_unop_point(op, x) {
                continue;
            }
            let vi = apply_un(op, &x);
            let (d1, d2) = un_derivs_1_2(op, x, vi);
            if !vi.is_finite() || !d1.is_finite() {
                continue;
            }
            // If value and first derivative are finite at a smooth point, d2 must never be NaN!
            assert!(
                !d2.is_nan(),
                "{op:?} at x={x:e}: spurious NaN in d2 (vi={vi:e}, d1={d1:e})"
            );

            // Check end-to-end CompiledDensity::log_density_hvp on points where d2 is finite.
            if d2.is_finite() {
                let mut hvp = [0.0];
                let res = density.log_density_hvp(&[x], &[1.0], &mut hvp, &mut sc);
                let lp = res.unwrap_or_else(|| {
                    panic!("{op:?} at x={x:e}: log_density_hvp returned None despite finite d1={d1:e}, d2={d2:e}")
                });
                assert_ieee_match(lp, vi, 1e-11, 1e-300, &format!("hvp lp {op:?} x={x:e}"));
                assert_ieee_match(hvp[0], d2, 1e-11, 1e-300, &format!("hvp d2 {op:?} x={x:e}"));
            }

            // Central FD of un_derivative where perturbation stays smooth and well-conditioned.
            if x.abs() <= 1e4 && (x == 0.0 || x.abs() >= 1e-6) {
                let h = 1e-6 * x.abs().max(1.0);
                if matches!(op, UnOp::Abs) && x.abs() <= 2.0 * h {
                    continue;
                }
                if matches!(
                    op,
                    UnOp::Ln | UnOp::Sqrt | UnOp::Lgamma | UnOp::AssertPosFinite
                ) && x <= 2.0 * h
                {
                    continue;
                }
                if matches!(op, UnOp::Ln1p) && (x + 1.0) <= 2.0 * h {
                    continue;
                }
                if matches!(op, UnOp::Recip | UnOp::PowI(-2 | -1)) && x.abs() <= 2.0 * h {
                    continue;
                }
                let vp = apply_un(op, &(x + h));
                let vm = apply_un(op, &(x - h));
                let d1p = un_derivative(op, x + h, vp);
                let d1m = un_derivative(op, x - h, vm);
                if d1p.is_finite() && d1m.is_finite() {
                    let fd = (d1p - d1m) / (2.0 * h);
                    if fd.is_finite() && d2.is_finite() {
                        let scale = 1.0 + d2.abs().max(fd.abs());
                        let err = (d2 - fd).abs() / scale;
                        assert!(
                            err < 1e-4,
                            "{op:?} at x={x:e}: d2={d2:e} vs fd={fd:e} (rel_err={err:e})"
                        );
                    }
                }
            }
        }
    }
}

fn is_smooth_binop_pair(op: BinOp, a: f64, b: f64) -> bool {
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    match op {
        BinOp::Div => b != 0.0,
        BinOp::LogDiffExp => a > b,
        BinOp::Max | BinOp::Min => (a - b).abs() > 0.0,
        BinOp::Log1pSqDiv => b > 0.0,
        _ => true,
    }
}

fn compiled_binop(op: BinOp) -> CompiledDensity {
    let mut b = NativeDensityBuilder::over_reals(2);
    let expr = match op {
        BinOp::Add => Expr::slot(0) + Expr::slot(1),
        BinOp::Sub => Expr::slot(0) - Expr::slot(1),
        BinOp::Mul => Expr::slot(0) * Expr::slot(1),
        BinOp::Div => Expr::slot(0) / Expr::slot(1),
        BinOp::LogAddExp => Expr::slot(0).log_add_exp(Expr::slot(1)),
        BinOp::LogDiffExp => Expr::slot(0).log_diff_exp(Expr::slot(1)),
        BinOp::Max => Expr::slot(0).fmax(Expr::slot(1)),
        BinOp::Min => Expr::slot(0).fmin(Expr::slot(1)),
        BinOp::Log1pSqDiv => Expr::slot(0).log1p_sq_div(Expr::slot(1)),
    };
    b.add_factor(&FactorKind::Expression, &[expr])
        .expect("add_factor");
    b.finish().expect("finish")
}

#[test]
fn hvp_binop_second_derivs_match_fd_across_smooth_edge_grid() {
    let mut sc = DensityScratch::default();
    let v = [0.73_f64, -0.41_f64];
    for op in ALL_BINOPS {
        let density = compiled_binop(op);
        assert!(density.supports_hvp(), "{op:?} must support HVP");
        for &a in &EDGE_GRID {
            for &b in &EDGE_GRID {
                if !is_smooth_binop_pair(op, a, b) {
                    continue;
                }
                let val = apply_bin(op, a, b);
                let (fa, fb, faa, fab, fbb) = bin_derivs_1_2(op, a, b);
                if !val.is_finite() || !fa.is_finite() || !fb.is_finite() {
                    continue;
                }
                assert!(
                    !faa.is_nan() && !fab.is_nan() && !fbb.is_nan(),
                    "{op:?} at ({a:e},{b:e}): spurious NaN in 2nd derivs ({faa:e},{fab:e},{fbb:e})"
                );

                // Check compiled HVP when 2nd partials are finite.
                let h0 = faa * v[0] + fab * v[1];
                let h1 = fab * v[0] + fbb * v[1];
                if h0.is_finite()
                    && h1.is_finite()
                    && faa.is_finite()
                    && fab.is_finite()
                    && fbb.is_finite()
                {
                    let mut hvp = [0.0; 2];
                    let res = density.log_density_hvp(&[a, b], &v, &mut hvp, &mut sc);
                    let lp = res.unwrap_or_else(|| {
                        panic!("{op:?} at ({a:e},{b:e}): log_density_hvp returned None despite finite Hessian")
                    });
                    assert_ieee_match(
                        lp,
                        val,
                        1e-11,
                        1e-300,
                        &format!("hvp lp {op:?} ({a:e},{b:e})"),
                    );
                    assert_ieee_match(
                        hvp[0],
                        h0,
                        1e-11,
                        1e-300,
                        &format!("hvp[0] {op:?} ({a:e},{b:e})"),
                    );
                    assert_ieee_match(
                        hvp[1],
                        h1,
                        1e-11,
                        1e-300,
                        &format!("hvp[1] {op:?} ({a:e},{b:e})"),
                    );
                }

                // Central FD check of grad along v where well-conditioned.
                if a.abs() <= 1e4
                    && b.abs() <= 1e4
                    && (a == 0.0 || a.abs() >= 1e-6)
                    && (b == 0.0 || b.abs() >= 1e-6)
                {
                    let scale_ab = a.abs().max(b.abs()).max(1.0);
                    let h = 1e-6 * scale_ab;
                    if matches!(op, BinOp::Max | BinOp::Min | BinOp::LogDiffExp)
                        && (a - b).abs() <= 4.0 * h
                    {
                        continue;
                    }
                    if matches!(op, BinOp::Div | BinOp::Log1pSqDiv) && b.abs() <= 4.0 * h {
                        continue;
                    }
                    let (mut gp, mut gm) = ([0.0; 2], [0.0; 2]);
                    let lp_p =
                        density.log_density_grad(&[a + h * v[0], b + h * v[1]], &mut gp, &mut sc);
                    let lp_m =
                        density.log_density_grad(&[a - h * v[0], b - h * v[1]], &mut gm, &mut sc);
                    if lp_p.is_finite() && lp_m.is_finite() && h0.is_finite() && h1.is_finite() {
                        let fd0 = (gp[0] - gm[0]) / (2.0 * h);
                        let fd1 = (gp[1] - gm[1]) / (2.0 * h);
                        let e0 = (h0 - fd0).abs() / (1.0 + h0.abs().max(fd0.abs()));
                        let e1 = (h1 - fd1).abs() / (1.0 + h1.abs().max(fd1.abs()));
                        assert!(
                            e0 < 1e-4 && e1 < 1e-4,
                            "{op:?} at ({a:e},{b:e}): ad=({h0:e},{h1:e}) fd=({fd0:e},{fd1:e}) err=({e0:e},{e1:e})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn hvp_div_zero_numerator_tiny_denominator_and_subnormal_scaling_regression() {
    // Regression: BinOp::Div HVP previously computed `2.0 * (a * inv) * (inv * inv)`,
    // causing spurious `0.0 * inf = NaN` at `(0.0, 1e-308)` and premature overflow at
    // `(1e-308, 1e-160)`.
    let (fa, fb, faa, fab, fbb) = bin_derivs_1_2(BinOp::Div, 0.0, 1e-308);
    assert_eq!(fa, 1e308);
    assert_eq!(fb, 0.0);
    assert_eq!(faa, 0.0);
    assert_eq!(fab, f64::NEG_INFINITY);
    assert_eq!(fbb, 0.0, "d^2(0/b)/db^2 must be 0.0, not NaN");

    // End-to-end: `0.0 / b` differentiated wrt `b` at `b = 1e-308` has exact HVP 0.0.
    let mut b = NativeDensityBuilder::over_reals(1);
    let expr = Expr::c(0.0) / Expr::slot(0);
    b.add_factor(&FactorKind::Expression, &[expr]).expect("add");
    let density = b.finish().expect("finish");
    let mut sc = DensityScratch::default();
    let mut hvp = [f64::NAN];
    let lp = density
        .log_density_hvp(&[1e-308], &[1.0], &mut hvp, &mut sc)
        .expect("must not return None");
    assert_eq!(lp, 0.0);
    assert_eq!(hvp[0], 0.0);

    // `(1e-308) / b` at `b = 1e-160`: exact fbb = 2e-308 / 1e-480 = 2e172 (finite!).
    let (_, _, _, _, fbb2) = bin_derivs_1_2(BinOp::Div, 1e-308, 1e-160);
    assert!(fbb2.is_finite(), "expected finite 2e172, got {fbb2:e}");
    assert_ieee_match(fbb2, 2e172, 1e-12, 0.0, "Div fbb (1e-308, 1e-160)");
}

#[test]
fn hvp_tanh_and_batched_program_lanes_match_scalar_across_edge_grid() {
    // 8-lane batch forces `Op::Un` / `Op::Tanh` / `Op::Bin` vector batches in `Program`.
    let mut b = NativeDensityBuilder::over_reals(8);
    let mut sum = Expr::c(0.0);
    for i in 0..8 {
        // `2 * sigmoid(2 * x) - 1` fuses to `Op::Tanh` in `Program`.
        let t = Expr::c(2.0) * (Expr::c(2.0) * Expr::slot(i)).sigmoid() - Expr::c(1.0);
        sum = sum + t;
    }
    b.add_factor(&FactorKind::Expression, &[sum]).expect("add");
    let density = b.finish().expect("finish");
    assert!(density.supports_hvp());

    let mut sc = DensityScratch::default();
    let v = [1.0; 8];
    for &x in &EDGE_GRID {
        if !x.is_finite() {
            continue;
        }
        let theta = [x; 8];
        let mut grad = [0.0; 8];
        let lp_g = density.log_density_grad(&theta, &mut grad, &mut sc);
        assert!(lp_g.is_finite(), "tanh batch grad lp at x={x:e}: {lp_g}");
        let mut hvp = [0.0; 8];
        let lp_h = density
            .log_density_hvp(&theta, &v, &mut hvp, &mut sc)
            .unwrap_or_else(|| panic!("tanh batch HVP returned None at x={x:e}"));
        let t = x.tanh();
        let want_d1 = 1.0 - t * t;
        let want_d2 = -2.0 * t * want_d1;
        assert_ieee_match(lp_h, 8.0 * t, 1e-11, 1e-13, &format!("tanh lp x={x:e}"));
        for lane in 0..8 {
            assert_ieee_match(
                grad[lane],
                want_d1,
                1e-11,
                1e-13,
                &format!("tanh d1 x={x:e}"),
            );
            assert_ieee_match(
                hvp[lane],
                want_d2,
                1e-11,
                1e-13,
                &format!("tanh d2 x={x:e}"),
            );
        }
    }
}

#[test]
fn hvp_hypot_and_logsumexp_rows_edge_matrix() {
    // Hypot via NativeDensityBuilder (exercises ArrayMap::Hypot in hvp.rs).
    let mut b = NativeDensityBuilder::over_reals(2);
    let h_expr = b.hypot(Expr::slot(0), Expr::slot(1)).expect("hypot");
    b.add_factor(&FactorKind::Expression, &[h_expr])
        .expect("add");
    let hypot_density = b.finish().expect("finish");
    assert!(hypot_density.supports_hvp());

    // LogSumExpRows (2-col) via NativeDensityBuilder.
    let mut bl = NativeDensityBuilder::over_reals(2);
    let lse_expr = bl
        .log_sum_exp_rows(1, 2, false, &[Expr::slot(0), Expr::slot(1)])
        .expect("lse")[0]
        .clone();
    bl.add_factor(&FactorKind::Expression, &[lse_expr])
        .expect("add");
    let lse_density = bl.finish().expect("finish");
    assert!(lse_density.supports_hvp());

    let mut sc = DensityScratch::default();
    let v = [0.6_f64, -0.8_f64];
    for &a in &EDGE_GRID {
        for &b_val in &EDGE_GRID {
            if !a.is_finite() || !b_val.is_finite() {
                continue;
            }
            // Hypot HVP vs analytic when finite and away from origin.
            if a != 0.0 || b_val != 0.0 {
                let mut hvp = [0.0; 2];
                let res = hypot_density.log_density_hvp(&[a, b_val], &v, &mut hvp, &mut sc);
                let r = a.hypot(b_val);
                if r.is_finite() && r > 1e-150 {
                    let lp = res
                        .unwrap_or_else(|| panic!("hypot HVP returned None at ({a:e}, {b_val:e})"));
                    assert_ieee_match(lp, r, 1e-11, 1e-300, &format!("hypot lp ({a:e},{b_val:e})"));
                    assert!(hvp[0].is_finite() && hvp[1].is_finite());
                }
            }
            // LogSumExp HVP vs BinOp::LogAddExp analytic Hessian.
            let mut hvp = [0.0; 2];
            let res = lse_density.log_density_hvp(&[a, b_val], &v, &mut hvp, &mut sc);
            let want_lp = apply_bin(BinOp::LogAddExp, a, b_val);
            if want_lp.is_finite() {
                let lp =
                    res.unwrap_or_else(|| panic!("lse HVP returned None at ({a:e}, {b_val:e})"));
                let (_, _, faa, fab, fbb) = bin_derivs_1_2(BinOp::LogAddExp, a, b_val);
                assert_ieee_match(
                    lp,
                    want_lp,
                    1e-11,
                    1e-13,
                    &format!("lse lp ({a:e},{b_val:e})"),
                );
                assert_ieee_match(
                    hvp[0],
                    faa * v[0] + fab * v[1],
                    1e-11,
                    1e-13,
                    &format!("lse hvp[0] ({a:e},{b_val:e})"),
                );
                assert_ieee_match(
                    hvp[1],
                    fab * v[0] + fbb * v[1],
                    1e-11,
                    1e-13,
                    &format!("lse hvp[1] ({a:e},{b_val:e})"),
                );
            }
        }
    }
}
