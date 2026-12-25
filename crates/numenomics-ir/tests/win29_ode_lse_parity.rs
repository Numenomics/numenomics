//! Permanent parity, adversarial bad-conditions, and release microbenchmark tests for Win #29:
//! - Fast flat-scalar ODE RHS evaluator (`ode.rs`)
//! - Zero-memset small-matrix fast path in `log_sum_exp_rows_forward` (`array_map.rs`)

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

mod common;

use common::{check_gradient, fixture, rng};
use numenomics_ir::graph::Expr;
use numenomics_ir::{CompiledScalarExpr, DensityScratch, ExprBatch, ExprBatchScratch, ModelGraph};
use serde_json::Value;

fn build_lse_batch(rows: usize, cols: usize) -> ExprBatch {
    let exprs: Vec<CompiledScalarExpr> = (0..rows)
        .map(|row| {
            let mut acc = Expr::Slot(row * cols);
            for j in 1..cols {
                acc = acc.log_add_exp(Expr::Slot(row * cols + j));
            }
            CompiledScalarExpr::from_expr(&acc)
        })
        .collect();
    ExprBatch::compile(exprs.iter(), rows * cols).unwrap()
}

fn ref_row_lse_and_softmax(row: &[f64]) -> (f64, Vec<f64>) {
    let mut m = row[0];
    for &v in &row[1..] {
        if v.is_nan() || v > m {
            m = v;
        }
    }
    if m.is_nan() {
        return (f64::NAN, vec![f64::NAN; row.len()]);
    }
    if m == f64::NEG_INFINITY {
        return (f64::NEG_INFINITY, vec![0.0; row.len()]);
    }
    if !m.is_finite() {
        return (m, vec![f64::NAN; row.len()]);
    }
    let exps: Vec<f64> = row.iter().map(|&v| (v - m).exp()).collect();
    let sum: f64 = exps.iter().sum();
    let lse = m + sum.ln();
    let sm = exps.into_iter().map(|e| e / sum).collect();
    (lse, sm)
}

#[test]
fn lse_rows_parity_across_shapes_and_bad_conditions() {
    let mut r = rng(2901);
    // Cover small fast-path shapes (including hmm42 12x3), edge cols 1 & 2, medium, and large shapes.
    for &(rows, cols) in &[
        (1, 1),
        (1, 2),
        (1, 3),
        (3, 2),
        (3, 3),
        (12, 3),
        (12, 10),
        (32, 8),
        (64, 10),
        (64, 64),
        (500, 10),
        (4, 64),
    ] {
        let batch = build_lse_batch(rows, cols);
        let mut sc = ExprBatchScratch::default();
        let n = rows * cols;
        let x: Vec<f64> = (0..n).map(|_| 3.0 * r.normal_f64()).collect();
        let seeds: Vec<f64> = (0..rows).map(|_| r.normal_f64()).collect();
        let mut out = vec![0.0; rows];
        let mut grad = vec![0.0; n];
        batch.eval(&x, &mut out, &mut sc);
        batch.accumulate_vjp(&seeds, &mut grad, &mut sc);

        for row in 0..rows {
            let (want_lse, want_sm) = ref_row_lse_and_softmax(&x[row * cols..(row + 1) * cols]);
            assert!(
                (out[row] - want_lse).abs() <= 1e-13 * (1.0 + want_lse.abs()),
                "({rows}x{cols}) row {row}: got {} vs want {want_lse}",
                out[row]
            );
            for j in 0..cols {
                let want_g = seeds[row] * want_sm[j];
                let got_g = grad[row * cols + j];
                assert!(
                    (got_g - want_g).abs() <= 1e-13 * (1.0 + want_g.abs()),
                    "({rows}x{cols}) grad[{row},{j}]: got {got_g} vs want {want_g}"
                );
            }
        }
    }
}

#[test]
fn lse_rows_adversarial_extreme_shifts_inf_equal_and_nan() {
    // Test across small (fast path) and large (vectorized path) matrix sizes.
    for &(rows, cols) in &[(6, 3), (6, 10), (40, 10)] {
        let batch = build_lse_batch(rows, cols);
        let mut sc = ExprBatchScratch::default();
        let mut x = vec![0.0; rows * cols];

        // Row 0: extreme positive shift +500
        for (j, slot) in x[..cols].iter_mut().enumerate() {
            *slot = 500.0 - 0.3 * j as f64;
        }
        // Row 1: extreme negative shift -500
        for j in 0..cols {
            x[cols + j] = -500.0 + 0.25 * j as f64;
        }
        // Row 2: all-equal entries
        for j in 0..cols {
            x[2 * cols + j] = -42.5;
        }
        // Row 3: mixed -inf and finite
        for j in 0..cols {
            x[3 * cols + j] = if j == cols / 2 {
                -7.25
            } else {
                f64::NEG_INFINITY
            };
        }
        // Row 4: all -inf
        for j in 0..cols {
            x[4 * cols + j] = f64::NEG_INFINITY;
        }
        // Row 5: NaN propagation
        for j in 0..cols {
            x[5 * cols + j] = if j == 1 { f64::NAN } else { 1.0 + j as f64 };
        }
        // Remaining rows: extreme mixed ±500
        for row in 6..rows {
            for j in 0..cols {
                x[row * cols + j] = if (row + j) % 2 == 0 { 500.0 } else { -500.0 };
            }
        }

        let seeds = vec![1.5; rows];
        let mut out = vec![0.0; rows];
        let mut grad = vec![0.0; rows * cols];
        batch.eval(&x, &mut out, &mut sc);
        batch.accumulate_vjp(&seeds, &mut grad, &mut sc);

        // Check rows 0..3 (finite)
        for row in 0..4 {
            let (want_lse, want_sm) = ref_row_lse_and_softmax(&x[row * cols..(row + 1) * cols]);
            assert!(
                (out[row] - want_lse).abs() <= 1e-12 * (1.0 + want_lse.abs()),
                "({rows}x{cols}) adversarial row {row}: {} vs {want_lse}",
                out[row]
            );
            for j in 0..cols {
                let want_g = seeds[row] * want_sm[j];
                assert!(
                    (grad[row * cols + j] - want_g).abs() <= 1e-12 * (1.0 + want_g.abs()),
                    "({rows}x{cols}) adversarial grad[{row},{j}]: {} vs {want_g}",
                    grad[row * cols + j]
                );
            }
        }
        // Row 2 all-equal exactness: lse = -42.5 + ln(cols)
        let exact_eq = -42.5 + (cols as f64).ln();
        assert!((out[2] - exact_eq).abs() < 1e-12);

        // Row 4 all -inf -> -inf output and 0 grad
        assert_eq!(out[4].to_bits(), f64::NEG_INFINITY.to_bits());
        for j in 0..cols {
            assert_eq!(grad[4 * cols + j], 0.0);
        }

        // Row 5 NaN -> NaN output and NaN grad
        assert!(out[5].is_nan(), "({rows}x{cols}) NaN row must output NaN");
        for j in 0..cols {
            assert!(
                grad[5 * cols + j].is_nan(),
                "({rows}x{cols}) NaN row grad[{j}] must be NaN"
            );
        }
    }
}

#[test]
fn epidemic_ode_parity_edge_cases_and_fd() {
    let mir = fixture("stan_density/epidemic.mir");
    let json: Value = serde_json::from_str(&fixture("stan_density/epidemic.json")).unwrap();

    // 1. Standard fixture points against BridgeStan reference.
    let model = ModelGraph::from_stan_mir(&mir, None, &json["data"].to_string()).unwrap();
    let density = model.compile_density().unwrap();
    let mut scratch = DensityScratch::default();
    let mut offset = None;
    for (k, p) in json["points"].as_array().unwrap().iter().enumerate() {
        let x: Vec<f64> = p["x"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let mut grad = vec![0.0; density.dim()];
        let lp = density.log_density_grad(&x, &mut grad, &mut scratch);
        if let Some(want_lp) = p["lp"].as_f64() {
            let want_grad: Vec<f64> = p["grad"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let off = *offset.get_or_insert(want_lp - lp);
            assert!(
                (lp + off - want_lp).abs() <= 1e-10 * (1.0 + want_lp.abs()),
                "epidemic point {k}: lp {} vs {want_lp}",
                lp + off
            );
            let top = want_grad.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
            for (i, (&g, &w)) in grad.iter().zip(&want_grad).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-10 * top,
                    "epidemic point {k} grad[{i}]: {g} vs {w}"
                );
            }
        } else {
            assert_eq!(lp, f64::NEG_INFINITY);
        }
    }

    // 2. Edge cases: n_times = 1, tiny t_span = 1e-5, and finite-difference gradient parity.
    for (label, data_str) in [
        ("n_times_1", r#"{"N": 1, "ts": [1.0], "y": [2.5]}"#),
        (
            "tiny_tspan",
            r#"{"N": 2, "ts": [1e-5, 2e-5], "y": [1.0, 1.0]}"#,
        ),
    ] {
        let edge_model = ModelGraph::from_stan_mir(&mir, None, data_str).unwrap();
        let edge_density = edge_model.compile_density().unwrap();
        let pt = vec![-0.4, -1.1, 0.2];
        let mut grad = vec![0.0; edge_density.dim()];
        let lp = edge_density.log_density_grad(&pt, &mut grad, &mut scratch);
        assert!(lp.is_finite(), "{label}: expected finite lp, got {lp}");
        check_gradient(
            &|x| {
                let mut sc = DensityScratch::default();
                let mut g = vec![0.0; edge_density.dim()];
                edge_density.log_density_grad(x, &mut g, &mut sc)
            },
            &grad,
            &pt,
            1e-5,
        );
    }
}

/// Release microbenchmark for Win #29 (run under `flock ~/.cache/10wh/timing.lock`):
/// `cargo test --release --manifest-path numenomics/Cargo.toml -p numenomics-ir --test win29_ode_lse_parity bench_win29_ode_and_lse -- --ignored --nocapture`
#[test]
#[ignore = "microbenchmark"]
fn bench_win29_ode_and_lse() {
    use std::hint::black_box;
    use std::path::Path;
    use std::process::Command;
    use std::time::Instant;

    fn median_us(mut f: impl FnMut()) -> f64 {
        let t0 = Instant::now();
        let mut n = 0_u32;
        while t0.elapsed().as_millis() < 40 {
            f();
            n += 1;
        }
        let n = (n / 2).max(1);
        let mut samples: Vec<f64> = (0..9)
            .map(|_| {
                let ts = Instant::now();
                for _ in 0..n {
                    f();
                }
                ts.elapsed().as_secs_f64() * 1e6 / f64::from(n)
            })
            .collect();
        samples.sort_by(f64::total_cmp);
        samples[4]
    }

    // 1. Epidemic fixture ODE
    {
        let mir = fixture("stan_density/epidemic.mir");
        let json: Value = serde_json::from_str(&fixture("stan_density/epidemic.json")).unwrap();
        let model = ModelGraph::from_stan_mir(&mir, None, &json["data"].to_string()).unwrap();
        let density = model.compile_density().unwrap();
        let x: Vec<f64> = json["points"][0]["x"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let mut sc = DensityScratch::default();
        let mut g = vec![0.0; density.dim()];
        let lp = density.log_density_grad(&x, &mut g, &mut sc);
        let gn: f64 = g
            .iter()
            .enumerate()
            .map(|(i, v)| v * (1.0 + i as f64))
            .sum();
        let us = median_us(|| {
            black_box(density.log_density_grad(black_box(&x), &mut g, &mut sc));
        });
        eprintln!("BENCH_ODE epidemic_fixture: {us:.2} us/eval  lp={lp:.12e}  gn={gn:.12e}");
    }

    // 2. Real Stan corpus models (pdb_lotka_volterra, pk_ode73, hmm42) if stanc & corpus exist.
    let home = std::env::var("HOME").unwrap_or_default();
    let stanc_candidates = [
        format!("{home}/.bridgestan/bridgestan-2.9.0/bin/stanc"),
        format!("{home}/.cmdstan/cmdstan-2.40.0/bin/stanc"),
    ];
    if let Some(stanc) = stanc_candidates.into_iter().find(|p| Path::new(p).exists()) {
        for model_name in ["pdb_lotka_volterra", "pk_ode73", "hmm42"] {
            let dir = format!("{home}/.cache/10wh/corpus/{model_name}");
            let stan_path = format!("{dir}/model.stan");
            let data_path = format!("{dir}/data.json");
            if !Path::new(&stan_path).exists() || !Path::new(&data_path).exists() {
                continue;
            }
            let out = Command::new(&stanc)
                .args(["--debug-mir", &stan_path])
                .output()
                .expect("run stanc");
            let mir = String::from_utf8(out.stdout).expect("utf8 mir");
            let data = std::fs::read_to_string(&data_path).expect("read data.json");
            let Ok(mg) = ModelGraph::from_stan_mir(&mir, None, &data) else {
                continue;
            };
            let Ok(density) = mg.compile_density() else {
                continue;
            };
            let x: Vec<f64> = (0..density.dim())
                .map(|i| 0.1 * ((i * 7 % 13) as f64 - 6.0) / 6.0)
                .collect();
            let mut sc = DensityScratch::default();
            let mut g = vec![0.0; density.dim()];
            let lp = density.log_density_grad(&x, &mut g, &mut sc);
            let gn: f64 = g
                .iter()
                .enumerate()
                .map(|(i, v)| v * (1.0 + i as f64))
                .sum();
            let us = median_us(|| {
                black_box(density.log_density_grad(black_box(&x), &mut g, &mut sc));
            });
            eprintln!("BENCH_CORPUS {model_name}: {us:.2} us/eval  lp={lp:.12e}  gn={gn:.12e}");
        }
    }

    // 3. LogSumExpRows shapes: hmm42 (12x3 x 155 calls), bnn (64x10), large (500x10).
    let mut r = rng(2999);
    for &(rows, cols, repeat) in &[(12, 3, 155), (64, 10, 1), (500, 10, 1)] {
        let batch = build_lse_batch(rows, cols);
        let x: Vec<f64> = (0..rows * cols).map(|_| 2.0 * r.normal_f64()).collect();
        let seeds: Vec<f64> = (0..rows).map(|_| r.normal_f64()).collect();
        let mut sc = ExprBatchScratch::default();
        let mut out = vec![0.0; rows];
        let mut grad = vec![0.0; rows * cols];
        batch.eval(&x, &mut out, &mut sc);
        batch.accumulate_vjp(&seeds, &mut grad, &mut sc);
        let checksum: f64 = out.iter().sum::<f64>() + grad.iter().sum::<f64>();
        let us = median_us(|| {
            for _ in 0..repeat {
                batch.eval(black_box(&x), &mut out, &mut sc);
                grad.fill(0.0);
                batch.accumulate_vjp(black_box(&seeds), &mut grad, &mut sc);
            }
            black_box((&out, &grad));
        });
        eprintln!(
            "BENCH_LSE {rows}x{cols} (x{repeat} calls): {us:.2} us  checksum={checksum:.12e}"
        );
    }
}
