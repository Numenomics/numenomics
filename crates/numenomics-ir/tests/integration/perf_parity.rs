//! Exact-math parity tests and release microbenchmark comparisons for:
//! - `numenomics_core::vmath::tanh` & `vmath::add_tanh_grad`
//! - Fused `Tanh` (`2 * sigmoid(2 * x) - 1`) forward + VJP in `Program` / `ExprBatch`
//! - Fused `LogSumExpRows` (`log_add_exp` chains) forward + VJP in `Program` / `ExprBatch`
//! - Zero-copy `faer` column-major GEMM vs `dense::gemm_add` + `transpose` (`500×64 @ 64×8`, `64×8 @ 8×10`)
//! - Reusable ODE scratch parity across repeated `Rk45::solve` evaluations

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use super::common;
use common::{fixture, rng};
use numenomics_core::dense::{gemm_add, transpose};
use numenomics_core::vmath;
use numenomics_ir::graph::Expr;
use numenomics_ir::{CompiledScalarExpr, DensityScratch, ExprBatch, ExprBatchScratch, ModelGraph};
use serde_json::Value;

fn central_fd(f: &mut impl FnMut(&[f64]) -> f64, x: &[f64]) -> Vec<f64> {
    let h = 1e-5;
    (0..x.len())
        .map(|i| {
            let mut xp = x.to_vec();
            let mut xm = x.to_vec();
            xp[i] += h;
            xm[i] -= h;
            (f(&xp) - f(&xm)) / (2.0 * h)
        })
        .collect()
}

#[test]
fn vmath_tanh_matches_std_across_full_range_and_special_values() {
    let mut xs: Vec<f64> = (-10_000..=10_000).map(|i| f64::from(i) * 0.01).collect();
    xs.extend([
        0.0,
        -0.0,
        1e-8,
        -1e-8,
        1e-12,
        -1e-12,
        0.249_999,
        -0.249_999,
        0.25,
        -0.25,
        20.0,
        -20.0,
        50.0,
        -50.0,
        100.0,
        -100.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ]);
    let mut out = vec![0.0; xs.len()];
    vmath::tanh(&xs, &mut out);

    let mut max_rel = 0.0_f64;
    for (&x, &got) in xs.iter().zip(&out) {
        let want = x.tanh();
        assert_eq!(
            got.is_sign_negative(),
            want.is_sign_negative(),
            "sign at x={x}"
        );
        let rel = (got - want).abs() / want.abs().max(1e-300);
        max_rel = max_rel.max(rel);
        assert!(rel < 1e-14, "x={x}: got={got:e} want={want:e} rel={rel:e}");
    }
    let mut nan_out = [0.0];
    vmath::tanh(&[f64::NAN], &mut nan_out);
    assert!(nan_out[0].is_nan());

    // Also verify `add_tanh_grad` matches `g * (1 - tanh(x)^2)`.
    let mut r = rng(17);
    let g: Vec<f64> = (0..xs.len()).map(|_| r.normal_f64()).collect();
    let init: Vec<f64> = (0..xs.len()).map(|_| r.normal_f64()).collect();
    let mut dst = init.clone();
    vmath::add_tanh_grad(&mut dst, &g, &out);
    for i in 0..xs.len() {
        let want = init[i] + g[i] * (1.0 - out[i] * out[i]);
        assert!(
            (dst[i] - want).abs() <= 1e-14 * (1.0 + want.abs()),
            "add_tanh_grad[{i}]: {} vs {want}",
            dst[i]
        );
    }
}

#[test]
fn fused_tanh_expr_batch_matches_fd_and_sigmoid_formula() {
    let n = 64;
    let mut r = rng(23);
    let x: Vec<f64> = (0..n).map(|_| 3.0 * r.normal_f64()).collect();
    let seeds: Vec<f64> = (0..n).map(|_| r.normal_f64()).collect();

    let exprs: Vec<CompiledScalarExpr> = (0..n)
        .map(|s| {
            let e = Expr::c(2.0) * (Expr::c(2.0) * Expr::Slot(s)).sigmoid() - Expr::c(1.0);
            CompiledScalarExpr::from_expr(&e)
        })
        .collect();
    let batch = ExprBatch::compile(exprs.iter(), n).unwrap();
    let mut sc = ExprBatchScratch::default();
    let mut out = vec![0.0; n];
    batch.eval(&x, &mut out, &mut sc);
    let mut grad = vec![0.0; n];
    batch.accumulate_vjp(&seeds, &mut grad, &mut sc);

    for i in 0..n {
        let sig_formula = 2.0 / (1.0 + (-2.0 * x[i]).exp()) - 1.0;
        assert!(
            (out[i] - sig_formula).abs() < 1e-13,
            "tanh[{i}]: {} vs {sig_formula}",
            out[i]
        );
    }

    let mut f = |pt: &[f64]| {
        batch.eval(pt, &mut out, &mut sc);
        out.iter().zip(&seeds).map(|(a, b)| a * b).sum::<f64>()
    };
    let fd = central_fd(&mut f, &x);
    let top = fd.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    for (i, (&g, &w)) in grad.iter().zip(&fd).enumerate() {
        assert!((g - w).abs() < 1e-7 * top, "tanh fd[{i}]: {g} vs {w}");
    }
}

#[test]
fn fused_log_sum_exp_rows_500x10_matches_sequential_and_fd() {
    let (rows, cols) = (500, 10);
    let dim = rows * cols;
    let mut r = rng(31);
    let mut x: Vec<f64> = (0..dim).map(|_| 4.0 * r.normal_f64()).collect();
    // Inject extreme shifts [-1000, +1000] into the first few rows.
    for j in 0..cols {
        x[j] = -1000.0 + (j as f64) * 0.25;
        x[cols + j] = 1000.0 - (j as f64) * 0.25;
        x[2 * cols + j] = if j % 2 == 0 { -1000.0 } else { 1000.0 };
    }
    let seeds: Vec<f64> = (0..rows).map(|_| r.normal_f64()).collect();

    let exprs: Vec<CompiledScalarExpr> = (0..rows)
        .map(|row| {
            let mut acc = Expr::Slot(row * cols);
            for j in 1..cols {
                acc = acc.log_add_exp(Expr::Slot(row * cols + j));
            }
            CompiledScalarExpr::from_expr(&acc)
        })
        .collect();
    let batch = ExprBatch::compile(exprs.iter(), dim).unwrap();
    let mut sc = ExprBatchScratch::default();
    let mut out = vec![0.0; rows];
    batch.eval(&x, &mut out, &mut sc);
    let mut grad = vec![0.0; dim];
    batch.accumulate_vjp(&seeds, &mut grad, &mut sc);

    // Compare against sequential `log_add_exp` reference.
    for row in 0..rows {
        let slice = &x[row * cols..(row + 1) * cols];
        let mut acc = slice[0];
        for &v in &slice[1..] {
            let (hi, lo) = (acc.max(v), acc.min(v));
            acc = hi + (lo - hi).exp().ln_1p();
        }
        assert!(
            (out[row] - acc).abs() < 1e-13 * (1.0 + acc.abs()),
            "lse[{row}]: {} vs {acc}",
            out[row]
        );
        for (j, &v) in slice.iter().enumerate() {
            let want = seeds[row] * (v - acc).exp();
            let got = grad[row * cols + j];
            assert!(
                (got - want).abs() < 1e-13 * (1.0 + want.abs()),
                "lse grad[{row},{j}]: {got} vs {want}"
            );
        }
    }

    // Finite-difference check on a smaller 10x10 batch.
    let (srows, scols) = (10, 10);
    let sx: Vec<f64> = (0..srows * scols).map(|_| 2.0 * r.normal_f64()).collect();
    let sseeds: Vec<f64> = (0..srows).map(|_| r.normal_f64()).collect();
    let sexprs: Vec<CompiledScalarExpr> = (0..srows)
        .map(|row| {
            let mut acc = Expr::Slot(row * scols);
            for j in 1..scols {
                acc = acc.log_add_exp(Expr::Slot(row * scols + j));
            }
            CompiledScalarExpr::from_expr(&acc)
        })
        .collect();
    let sbatch = ExprBatch::compile(sexprs.iter(), srows * scols).unwrap();
    let mut sout = vec![0.0; srows];
    sbatch.eval(&sx, &mut sout, &mut sc);
    let mut sgrad = vec![0.0; srows * scols];
    sbatch.accumulate_vjp(&sseeds, &mut sgrad, &mut sc);
    let mut f = |pt: &[f64]| {
        sbatch.eval(pt, &mut sout, &mut sc);
        sout.iter().zip(&sseeds).map(|(a, b)| a * b).sum::<f64>()
    };
    let fd = central_fd(&mut f, &sx);
    let top = fd.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    for (i, (&g, &w)) in sgrad.iter().zip(&fd).enumerate() {
        assert!((g - w).abs() < 1e-7 * top, "lse fd[{i}]: {g} vs {w}");
    }
}

#[test]
fn ode_reused_scratch_is_bit_exact_across_repeated_solves() {
    let mir = fixture("stan_density/epidemic.mir");
    let json: Value = serde_json::from_str(&fixture("stan_density/epidemic.json")).unwrap();
    let model = ModelGraph::from_stan_mir(&mir, None, &json["data"].to_string()).unwrap();
    let density = model.compile_density().unwrap();
    let points: Vec<Vec<f64>> = json["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            p["x"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        })
        .collect();
    let mut scratch = DensityScratch::default();
    let mut first_pass = Vec::with_capacity(points.len());
    for pt in &points {
        let mut grad = vec![0.0; density.dim()];
        let lp = density.log_density_grad(pt, &mut grad, &mut scratch);
        first_pass.push((lp, grad));
    }
    for _ in 0..5 {
        for (pt, (want_lp, want_grad)) in points.iter().zip(&first_pass) {
            let mut grad = vec![0.0; density.dim()];
            let lp = density.log_density_grad(pt, &mut grad, &mut scratch);
            assert_eq!(lp.to_bits(), want_lp.to_bits());
            for (g, w) in grad.iter().zip(want_grad) {
                assert_eq!(g.to_bits(), w.to_bits());
            }
        }
    }
}

#[cfg(feature = "faer")]
#[test]
fn faer_matmul_parity_and_bnn_pipeline_bench() {
    let mut r = rng(42);
    let (n_obs, d_in, d_hid, d_out) = (500, 64, 8, 10);
    let x_mat: Vec<f64> = (0..n_obs * d_in).map(|_| 0.25 * r.normal_f64()).collect();
    let w1: Vec<f64> = (0..d_in * d_hid).map(|_| 0.25 * r.normal_f64()).collect();
    let g_h: Vec<f64> = (0..n_obs * d_hid).map(|_| r.normal_f64()).collect();

    // Verify zero-copy faer forward + VJP matches old gemm_add + transpose to < 1e-12.
    let mut old_out = vec![0.0; n_obs * d_hid];
    gemm_add((n_obs, d_in, d_hid), &x_mat, &w1, &mut old_out);
    let mut old_gx = vec![0.0; n_obs * d_in];
    let mut old_gw = vec![0.0; d_in * d_hid];
    let mut w1t = vec![0.0; d_in * d_hid];
    let mut xt = vec![0.0; n_obs * d_in];
    transpose(d_in, d_hid, &w1, &mut w1t);
    gemm_add((n_obs, d_hid, d_in), &g_h, &w1t, &mut old_gx);
    transpose(n_obs, d_in, &x_mat, &mut xt);
    gemm_add((d_in, n_obs, d_hid), &xt, &g_h, &mut old_gw);

    let mut faer_out = vec![0.0; n_obs * d_hid];
    let mut faer_gx = vec![0.0; n_obs * d_in];
    let mut faer_gw = vec![0.0; d_in * d_hid];
    faer::linalg::matmul::matmul(
        faer::MatMut::from_column_major_slice_mut(&mut faer_out, n_obs, d_hid),
        faer::Accum::Replace,
        faer::MatRef::from_column_major_slice(&x_mat, n_obs, d_in),
        faer::MatRef::from_column_major_slice(&w1, d_in, d_hid),
        1.0,
        faer::Par::Seq,
    );
    faer::linalg::matmul::matmul(
        faer::MatMut::from_column_major_slice_mut(&mut faer_gx, n_obs, d_in),
        faer::Accum::Add,
        faer::MatRef::from_column_major_slice(&g_h, n_obs, d_hid),
        faer::MatRef::from_column_major_slice(&w1, d_in, d_hid).transpose(),
        1.0,
        faer::Par::Seq,
    );
    faer::linalg::matmul::matmul(
        faer::MatMut::from_column_major_slice_mut(&mut faer_gw, d_in, d_hid),
        faer::Accum::Add,
        faer::MatRef::from_column_major_slice(&x_mat, n_obs, d_in).transpose(),
        faer::MatRef::from_column_major_slice(&g_h, n_obs, d_hid),
        1.0,
        faer::Par::Seq,
    );

    let max_diff = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    };
    assert!(max_diff(&old_out, &faer_out) < 1e-12);
    assert!(max_diff(&old_gx, &faer_gx) < 1e-12);
    assert!(max_diff(&old_gw, &faer_gw) < 1e-12);

    // Also validate 64x8 @ 8x10 logits shape.
    let a2: Vec<f64> = (0..64 * d_hid).map(|_| 0.25 * r.normal_f64()).collect();
    let w2: Vec<f64> = (0..d_hid * d_out).map(|_| 0.25 * r.normal_f64()).collect();
    let mut ref2 = vec![0.0; 64 * d_out];
    let mut got2 = vec![0.0; 64 * d_out];
    gemm_add((64, d_hid, d_out), &a2, &w2, &mut ref2);
    faer::linalg::matmul::matmul(
        faer::MatMut::from_column_major_slice_mut(&mut got2, 64, d_out),
        faer::Accum::Replace,
        faer::MatRef::from_column_major_slice(&a2, 64, d_hid),
        faer::MatRef::from_column_major_slice(&w2, d_hid, d_out),
        1.0,
        faer::Par::Seq,
    );
    assert!(max_diff(&ref2, &got2) < 1e-12);
}

/// Run with `cargo test --release --manifest-path numenomics/Cargo.toml -p numenomics-ir --test integration perf_parity::bench_bnn_kernels -- --ignored --nocapture`
#[cfg(feature = "faer")]
#[test]
#[ignore = "microbenchmark"]
fn bench_bnn_kernels() {
    use std::hint::black_box;
    use std::time::Instant;

    let mut r = rng(99);
    let (n_obs, d_in, d_hid, d_out) = (500, 64, 8, 10);
    let iters = 2_000_usize;

    // 1. MatMul 500x64 @ 64x8 forward + VJP (old gemm_add+transpose vs faer zero-copy)
    let a: Vec<f64> = (0..n_obs * d_in).map(|_| 0.2 * r.normal_f64()).collect();
    let b: Vec<f64> = (0..d_in * d_hid).map(|_| 0.2 * r.normal_f64()).collect();
    let g_out: Vec<f64> = (0..n_obs * d_hid).map(|_| r.normal_f64()).collect();
    let mut out = vec![0.0; n_obs * d_hid];
    let mut ga = vec![0.0; n_obs * d_in];
    let mut gb = vec![0.0; d_in * d_hid];
    let mut at = vec![0.0; n_obs * d_in];
    let mut bt = vec![0.0; d_in * d_hid];

    let t0 = Instant::now();
    for _ in 0..iters {
        out.fill(0.0);
        gemm_add((n_obs, d_in, d_hid), &a, &b, &mut out);
        ga.fill(0.0);
        gb.fill(0.0);
        transpose(d_in, d_hid, &b, &mut bt);
        gemm_add((n_obs, d_hid, d_in), &g_out, &bt, &mut ga);
        transpose(n_obs, d_in, &a, &mut at);
        gemm_add((d_in, n_obs, d_hid), &at, &g_out, &mut gb);
        black_box((&out, &ga, &gb));
    }
    let old_mm_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        faer::linalg::matmul::matmul(
            faer::MatMut::from_column_major_slice_mut(&mut out, n_obs, d_hid),
            faer::Accum::Replace,
            faer::MatRef::from_column_major_slice(&a, n_obs, d_in),
            faer::MatRef::from_column_major_slice(&b, d_in, d_hid),
            1.0,
            faer::Par::Seq,
        );
        ga.fill(0.0);
        gb.fill(0.0);
        let g_mat = faer::MatRef::from_column_major_slice(&g_out, n_obs, d_hid);
        faer::linalg::matmul::matmul(
            faer::MatMut::from_column_major_slice_mut(&mut ga, n_obs, d_in),
            faer::Accum::Add,
            g_mat,
            faer::MatRef::from_column_major_slice(&b, d_in, d_hid).transpose(),
            1.0,
            faer::Par::Seq,
        );
        faer::linalg::matmul::matmul(
            faer::MatMut::from_column_major_slice_mut(&mut gb, d_in, d_hid),
            faer::Accum::Add,
            faer::MatRef::from_column_major_slice(&a, n_obs, d_in).transpose(),
            g_mat,
            1.0,
            faer::Par::Seq,
        );
        black_box((&out, &ga, &gb));
    }
    let faer_mm_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 2. Tanh 4000 elems forward + VJP (unfused 4-pass 2*sigmoid(2x)-1 vs fused vmath::tanh + add_tanh_grad)
    let n_tanh = n_obs * d_hid;
    let tx: Vec<f64> = (0..n_tanh).map(|_| r.normal_f64()).collect();
    let tg: Vec<f64> = (0..n_tanh).map(|_| r.normal_f64()).collect();
    let mut t2x = vec![0.0; n_tanh];
    let mut tsig = vec![0.0; n_tanh];
    let mut taux = vec![0.0; n_tanh];
    let mut tout = vec![0.0; n_tanh];
    let mut tgx = vec![0.0; n_tanh];

    let t2 = Instant::now();
    for _ in 0..iters {
        vmath::zip_with(
            |x, y| x * y,
            vmath::Operand::Slice(&tx),
            vmath::Operand::Same(2.0),
            &mut t2x,
        );
        vmath::softplus(&t2x, &mut taux, &mut tsig);
        vmath::zip_with(
            |s, _| 2.0 * s - 1.0,
            vmath::Operand::Slice(&tsig),
            vmath::Operand::Same(0.0),
            &mut tout,
        );
        tgx.fill(0.0);
        for i in 0..n_tanh {
            let s = tsig[i];
            tgx[i] += tg[i] * 4.0 * s * (1.0 - s);
        }
        black_box((&tout, &tgx));
    }
    let old_tanh_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t3 = Instant::now();
    for _ in 0..iters {
        vmath::tanh(&tx, &mut tout);
        tgx.fill(0.0);
        vmath::add_tanh_grad(&mut tgx, &tg, &tout);
        black_box((&tout, &tgx));
    }
    let new_tanh_us = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 3. LogSumExpRows 500x10 forward + VJP (9 sequential vmath::log_add_exp passes vs ExprBatch fused LogSumExpRows)
    let lse_x: Vec<f64> = (0..n_obs * d_out).map(|_| 2.0 * r.normal_f64()).collect();
    let lse_g: Vec<f64> = (0..n_obs).map(|_| r.normal_f64()).collect();
    let lse_exprs: Vec<CompiledScalarExpr> = (0..n_obs)
        .map(|row| {
            let mut acc = Expr::Slot(row * d_out);
            for j in 1..d_out {
                acc = acc.log_add_exp(Expr::Slot(row * d_out + j));
            }
            CompiledScalarExpr::from_expr(&acc)
        })
        .collect();
    let lse_batch = ExprBatch::compile(lse_exprs.iter(), n_obs * d_out).unwrap();
    let mut lse_sc = ExprBatchScratch::default();
    let mut lse_out = vec![0.0; n_obs];
    let mut lse_grad = vec![0.0; n_obs * d_out];

    // Sequential 9-step LogAddExp baseline (row-sliced per column).
    let cols_buf: Vec<Vec<f64>> = (0..d_out)
        .map(|j| (0..n_obs).map(|i| lse_x[i * d_out + j]).collect())
        .collect();
    let mut acc_buf = vec![0.0; n_obs];
    let mut next_buf = vec![0.0; n_obs];
    let mut da_bufs = vec![vec![0.0; n_obs]; d_out - 1];
    let mut db_bufs = vec![vec![0.0; n_obs]; d_out - 1];
    let mut g_acc = vec![0.0; n_obs];
    let mut g_cols = vec![vec![0.0; n_obs]; d_out];

    let t4 = Instant::now();
    for _ in 0..iters {
        acc_buf.copy_from_slice(&cols_buf[0]);
        for j in 1..d_out {
            vmath::log_add_exp(
                &acc_buf,
                &cols_buf[j],
                &mut next_buf,
                &mut da_bufs[j - 1],
                &mut db_bufs[j - 1],
            );
            acc_buf.copy_from_slice(&next_buf);
        }
        g_acc.copy_from_slice(&lse_g);
        for j in (1..d_out).rev() {
            g_cols[j].fill(0.0);
            vmath::add_product(
                &mut g_cols[j],
                &g_acc,
                vmath::Operand::Slice(&db_bufs[j - 1]),
            );
            for i in 0..n_obs {
                g_acc[i] *= da_bufs[j - 1][i];
            }
        }
        g_cols[0].copy_from_slice(&g_acc);
        black_box((&acc_buf, &g_cols));
    }
    let old_lse_us = t4.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t5 = Instant::now();
    for _ in 0..iters {
        lse_batch.eval(&lse_x, &mut lse_out, &mut lse_sc);
        lse_grad.fill(0.0);
        lse_batch.accumulate_vjp(&lse_g, &mut lse_grad, &mut lse_sc);
        black_box((&lse_out, &lse_grad));
    }
    let new_lse_us = t5.elapsed().as_secs_f64() * 1e6 / iters as f64;

    eprintln!(
        "MatMul 500x64 @ 64x8 (fwd+vjp): old={old_mm_us:.2}us  faer={faer_mm_us:.2}us  speedup={:.2}x",
        old_mm_us / faer_mm_us
    );
    eprintln!(
        "Tanh 4000 elems      (fwd+vjp): old={old_tanh_us:.2}us  new={new_tanh_us:.2}us  speedup={:.2}x",
        old_tanh_us / new_tanh_us
    );
    eprintln!(
        "LogSumExpRows 500x10 (fwd+vjp): old={old_lse_us:.2}us  new={new_lse_us:.2}us  speedup={:.2}x",
        old_lse_us / new_lse_us
    );
}
