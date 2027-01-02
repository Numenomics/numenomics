//! Ablation benchmark for `#392` Part 1:
//! CPU Lockstep `W = 4` AVX2 Adjusted MAMS vs Scalar Adjusted MAMS.
//!
//! Run with:
//! ```bash
//! CARGO_INCREMENTAL=0 cargo run --release -p numenomics-engine --example ablation_lockstep4_mams
//! ```

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use numenomics_algo::mams::{MamsChainOutput, MamsConfig, run_mams_chain};
use numenomics_algo::mams_lockstep4::{Batch4GradEvaluator, run_mams_lockstep4};
use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::stats::median;
use numenomics_core::vmath;
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
use numenomics_ir::graph::{BinOp, Expr, FactorKind, UnOp};
use numenomics_ir::{
    CompiledDensity, DensityScratch, DensityScratch4Wide, NativeDensityBuilder, packed_lower_idx,
};
use rayon::prelude::*;

const SEEDS: [u64; 5] = [101, 202, 303, 404, 505];

// ============================================================================
// Evaluator Wrapper over CompiledDensity (both scalar & 4-wide lockstep)
// ============================================================================

struct CompiledEval {
    density: Arc<CompiledDensity>,
    scratch1: DensityScratch,
    scratch4: DensityScratch4Wide,
}

impl CompiledEval {
    fn new(density: Arc<CompiledDensity>) -> Self {
        Self {
            density,
            scratch1: DensityScratch::default(),
            scratch4: DensityScratch4Wide::default(),
        }
    }
}

impl DensityEvaluator for CompiledEval {
    fn dim(&self) -> usize {
        self.density.dim()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let lp = self.density.log_density(theta, &mut self.scratch1);
        if lp.is_finite() {
            Ok(EvalOutcome::Finite(lp))
        } else if lp == f64::NEG_INFINITY {
            Ok(EvalOutcome::OutsideSupport)
        } else {
            Err(OracleError::NonFiniteOutput {
                detail: format!("log_density={lp}"),
            })
        }
    }
}

impl GradEvaluator for CompiledEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let lp = self
            .density
            .log_density_grad(theta, grad_out, &mut self.scratch1);
        if lp.is_finite() {
            Ok(EvalOutcome::Finite(lp))
        } else if lp == f64::NEG_INFINITY {
            Ok(EvalOutcome::OutsideSupport)
        } else {
            Err(OracleError::NonFiniteOutput {
                detail: format!("log_density_grad={lp}"),
            })
        }
    }
}

impl Batch4GradEvaluator for CompiledEval {
    fn log_density_4wide(&mut self, theta4: &[[f64; 4]]) -> [f64; 4] {
        self.density.log_density_4wide(theta4, &mut self.scratch4)
    }

    fn log_density_grad_4wide(&mut self, theta4: &[[f64; 4]], grad4: &mut [[f64; 4]]) -> [f64; 4] {
        self.density
            .log_density_grad_4wide(theta4, grad4, &mut self.scratch4)
    }
}

// ============================================================================
// Deterministic Synthetic Data & Model Builders (M1 .. M4)
// ============================================================================

fn build_m1_logistic() -> Arc<CompiledDensity> {
    // M1: High-N Logistic / GLM (N=5000, D=25): intercept + 24 predictors.
    const N: usize = 5000;
    const D: usize = 25;
    let mut rng = Substream::new(1001, PhaseDomain::Pilot, 0, 0);
    let mut x_col_major = vec![0.0_f64; N * D];
    for i in 0..N {
        x_col_major[i] = 1.0; // intercept column
    }
    for j in 1..D {
        for i in 0..N {
            x_col_major[i + N * j] = rng.normal_f64();
        }
    }
    let mut true_beta = [0.0_f64; D];
    true_beta[0] = -0.25;
    for j in 1..D {
        true_beta[j] = 0.35 * rng.normal_f64() / ((D - 1) as f64).sqrt();
    }
    let mut y = vec![false; N];
    for i in 0..N {
        let mut eta = 0.0;
        for j in 0..D {
            eta += x_col_major[i + N * j] * true_beta[j];
        }
        let p = 1.0 / (1.0 + (-eta).exp());
        y[i] = rng.uniform_f64() < p;
    }

    let mut b = NativeDensityBuilder::over_reals(D);
    let slots: Vec<Expr> = (0..D).map(Expr::slot).collect();
    b.add_factor(
        &FactorKind::Normal,
        &[slots[0].clone(), Expr::Const(0.0), Expr::Const(2.5)],
    )
    .unwrap();
    for j in 1..D {
        b.add_factor(
            &FactorKind::Normal,
            &[slots[j].clone(), Expr::Const(0.0), Expr::Const(1.0)],
        )
        .unwrap();
    }
    let etas = b.const_mat_mul(N, D, x_col_major, 1, &slots).unwrap();
    for i in 0..N {
        b.add_factor(&FactorKind::BernoulliLogit { y: y[i] }, &[etas[i].clone()])
            .unwrap();
    }
    Arc::new(b.finish().unwrap())
}

fn build_m2_hierarchical_normal() -> Arc<CompiledDensity> {
    // M2: High-D Hierarchical Normal / Radon-like (D=256, N=2000).
    // Params: mu_a (0), log_sigma_a (1), b (2), log_sigma_y (3), z[0..252] (4..256).
    const N: usize = 2000;
    const J: usize = 252;
    const D: usize = 4 + J;
    let mut rng = Substream::new(2002, PhaseDomain::Pilot, 0, 0);

    let true_mu_a = 1.2;
    let true_sigma_a = 0.55;
    let true_b = -0.65;
    let true_sigma_y = 0.75;
    let true_a: Vec<f64> = (0..J)
        .map(|_| true_mu_a + true_sigma_a * rng.normal_f64())
        .collect();

    let mut group = vec![0_usize; N];
    let mut x = vec![0.0_f64; N];
    let mut y = vec![0.0_f64; N];
    for i in 0..N {
        let g = if i < J {
            i
        } else {
            (rng.next_u64() as usize) % J
        };
        group[i] = g;
        x[i] = rng.normal_f64();
        y[i] = true_a[g] + true_b * x[i] + true_sigma_y * rng.normal_f64();
    }

    let mut b = NativeDensityBuilder::over_reals(D);
    let mu_a = Expr::slot(0);
    let log_sigma_a = Expr::slot(1);
    let slope_b = Expr::slot(2);
    let log_sigma_y = Expr::slot(3);
    let sigma_a = b
        .bind(&Expr::Un(UnOp::Exp, Arc::new(log_sigma_a.clone())))
        .unwrap();
    let sigma_y = b
        .bind(&Expr::Un(UnOp::Exp, Arc::new(log_sigma_y.clone())))
        .unwrap();

    b.add_log_density(&log_sigma_a).unwrap();
    b.add_log_density(&log_sigma_y).unwrap();
    b.add_factor(
        &FactorKind::Normal,
        &[mu_a.clone(), Expr::Const(0.0), Expr::Const(2.0)],
    )
    .unwrap();
    b.add_factor(
        &FactorKind::Normal,
        &[sigma_a.clone(), Expr::Const(0.0), Expr::Const(1.0)],
    )
    .unwrap();
    b.add_factor(
        &FactorKind::Normal,
        &[slope_b.clone(), Expr::Const(0.0), Expr::Const(2.0)],
    )
    .unwrap();
    b.add_factor(
        &FactorKind::Normal,
        &[sigma_y.clone(), Expr::Const(0.0), Expr::Const(1.0)],
    )
    .unwrap();

    let mut a_group = Vec::with_capacity(J);
    for g in 0..J {
        let zg = Expr::slot(4 + g);
        b.add_factor(&FactorKind::StdNormal, std::slice::from_ref(&zg))
            .unwrap();
        let ag = b
            .bind(&Expr::Bin(
                BinOp::Add,
                Arc::new(mu_a.clone()),
                Arc::new(Expr::Bin(
                    BinOp::Mul,
                    Arc::new(sigma_a.clone()),
                    Arc::new(zg),
                )),
            ))
            .unwrap();
        a_group.push(ag);
    }

    for i in 0..N {
        let eta = Expr::Bin(
            BinOp::Add,
            Arc::new(a_group[group[i]].clone()),
            Arc::new(Expr::Bin(
                BinOp::Mul,
                Arc::new(Expr::Const(x[i])),
                Arc::new(slope_b.clone()),
            )),
        );
        b.add_factor(
            &FactorKind::Normal,
            &[Expr::Const(y[i]), eta, sigma_y.clone()],
        )
        .unwrap();
    }
    Arc::new(b.finish().unwrap())
}

fn build_m3_linear_regression() -> Arc<CompiledDensity> {
    // M3: Large Linear Regression / Diamonds-like (N=5000, D=26):
    // intercept + 24 predictors + log_sigma (26 unconstrained parameters).
    const N: usize = 5000;
    const P: usize = 25;
    const D: usize = 26;
    let mut rng = Substream::new(3003, PhaseDomain::Pilot, 0, 0);

    let mut x_col_major = vec![0.0_f64; N * P];
    for i in 0..N {
        x_col_major[i] = 1.0;
    }
    for j in 1..P {
        for i in 0..N {
            x_col_major[i + N * j] = rng.normal_f64();
        }
    }
    let mut true_beta = [0.0_f64; P];
    true_beta[0] = 0.25;
    for j in 1..P {
        true_beta[j] = 0.20 * rng.normal_f64() / ((P - 1) as f64).sqrt();
    }
    let true_sigma = 0.8;
    let mut y = vec![0.0_f64; N];
    for i in 0..N {
        let mut mu = 0.0;
        for j in 0..P {
            mu += x_col_major[i + N * j] * true_beta[j];
        }
        y[i] = mu + true_sigma * rng.normal_f64();
    }

    let mut b = NativeDensityBuilder::over_reals(D);
    let beta_slots: Vec<Expr> = (0..P).map(Expr::slot).collect();
    let log_sigma = Expr::slot(P);
    let sigma = b
        .bind(&Expr::Un(UnOp::Exp, Arc::new(log_sigma.clone())))
        .unwrap();
    b.add_log_density(&log_sigma).unwrap();
    b.add_factor(
        &FactorKind::Normal,
        &[beta_slots[0].clone(), Expr::Const(0.0), Expr::Const(5.0)],
    )
    .unwrap();
    for j in 1..P {
        b.add_factor(
            &FactorKind::Normal,
            &[beta_slots[j].clone(), Expr::Const(0.0), Expr::Const(2.0)],
        )
        .unwrap();
    }
    b.add_factor(
        &FactorKind::Normal,
        &[sigma.clone(), Expr::Const(0.0), Expr::Const(2.0)],
    )
    .unwrap();

    let mu = b.const_mat_mul(N, P, x_col_major, 1, &beta_slots).unwrap();
    for i in 0..N {
        b.add_factor(
            &FactorKind::Normal,
            &[Expr::Const(y[i]), mu[i].clone(), sigma.clone()],
        )
        .unwrap();
    }
    Arc::new(b.finish().unwrap())
}

fn build_m4_poisson_gp() -> Arc<CompiledDensity> {
    // M4: Poisson GP / Uncollapsed Smooth High-D (D=100, N=500):
    // mu (0), log_alpha (1), log_rho (2), z[0..97] (3..100).
    // K_ij = alpha^2 * exp(-0.5 * (s_i - s_j)^2 / rho^2) + 1e-2 * delta_ij
    // L = cholesky(K), f = L @ z, y[i] ~ Poisson(exp(mu + f[loc[i]])).
    const M: usize = 97;
    const D: usize = 3 + M;
    const N: usize = 500;
    let mut rng = Substream::new(4004, PhaseDomain::Pilot, 0, 0);

    let coords: Vec<f64> = (0..M)
        .map(|i| 30.0 * (i as f64) / ((M - 1) as f64))
        .collect();
    let true_mu = 0.6;
    let true_alpha = 0.5;
    let true_rho = 0.85;
    let mut k_true = vec![0.0_f64; M * M];
    for i in 0..M {
        for j in 0..=i {
            let d = coords[i] - coords[j];
            let v = true_alpha * true_alpha * (-0.5 * d * d / (true_rho * true_rho)).exp()
                + if i == j { 1e-2 } else { 0.0 };
            k_true[i * M + j] = v;
            k_true[j * M + i] = v;
        }
    }
    let mut l_true = vec![0.0_f64; M * M];
    for i in 0..M {
        for j in 0..=i {
            let mut s = k_true[i * M + j];
            for k in 0..j {
                s -= l_true[i * M + k] * l_true[j * M + k];
            }
            l_true[i * M + j] = if i == j {
                s.sqrt()
            } else {
                s / l_true[j * M + j]
            };
        }
    }
    let z_true: Vec<f64> = (0..M).map(|_| rng.normal_f64()).collect();
    let mut f_true = vec![0.0_f64; M];
    for i in 0..M {
        let mut s = 0.0;
        for j in 0..=i {
            s += l_true[i * M + j] * z_true[j];
        }
        f_true[i] = s;
    }

    let mut loc = vec![0_usize; N];
    let mut y = vec![0_u64; N];
    for i in 0..N {
        let g = i % M;
        loc[i] = g;
        let rate = (true_mu + f_true[g]).exp();
        let l_thresh = (-rate).exp();
        let mut k = 0_u64;
        let mut p = 1.0_f64;
        loop {
            p *= rng.uniform_f64().max(1e-15);
            if p <= l_thresh {
                break;
            }
            k += 1;
        }
        y[i] = k;
    }

    let mut b = NativeDensityBuilder::over_reals(D);
    let mu = Expr::slot(0);
    let log_alpha = Expr::slot(1);
    let log_rho = Expr::slot(2);
    let z_slots: Vec<Expr> = (0..M).map(|m| Expr::slot(3 + m)).collect();

    b.add_factor(
        &FactorKind::Normal,
        &[mu.clone(), Expr::Const(0.5), Expr::Const(1.0)],
    )
    .unwrap();
    b.add_factor(
        &FactorKind::Normal,
        &[log_alpha.clone(), Expr::Const(-0.7), Expr::Const(0.25)],
    )
    .unwrap();
    b.add_factor(
        &FactorKind::Normal,
        &[log_rho.clone(), Expr::Const(0.0), Expr::Const(0.25)],
    )
    .unwrap();
    for zm in &z_slots {
        b.add_factor(&FactorKind::StdNormal, std::slice::from_ref(zm))
            .unwrap();
    }

    let alpha2 = b
        .bind(&Expr::Un(
            UnOp::Exp,
            Arc::new(Expr::Bin(
                BinOp::Mul,
                Arc::new(Expr::Const(2.0)),
                Arc::new(log_alpha.clone()),
            )),
        ))
        .unwrap();
    let neg_inv_2rho2 = b
        .bind(&Expr::Bin(
            BinOp::Mul,
            Arc::new(Expr::Const(-0.5)),
            Arc::new(Expr::Un(
                UnOp::Exp,
                Arc::new(Expr::Bin(
                    BinOp::Mul,
                    Arc::new(Expr::Const(-2.0)),
                    Arc::new(log_rho.clone()),
                )),
            )),
        ))
        .unwrap();
    let diag_val = b
        .bind(&Expr::Bin(
            BinOp::Add,
            Arc::new(alpha2.clone()),
            Arc::new(Expr::Const(1e-2)),
        ))
        .unwrap();

    let n_packed = packed_lower_idx(M, 0);
    let mut k_packed = Vec::with_capacity(n_packed);
    for i in 0..M {
        for j in 0..=i {
            if i == j {
                k_packed.push(diag_val.clone());
            } else {
                let d = coords[i] - coords[j];
                let d2 = d * d;
                let exponent = Expr::Bin(
                    BinOp::Mul,
                    Arc::new(Expr::Const(d2)),
                    Arc::new(neg_inv_2rho2.clone()),
                );
                let kern = Expr::Bin(
                    BinOp::Mul,
                    Arc::new(alpha2.clone()),
                    Arc::new(Expr::Un(UnOp::Exp, Arc::new(exponent))),
                );
                k_packed.push(b.bind(&kern).unwrap());
            }
        }
    }

    let l_packed = b.cholesky_op(M, &k_packed).unwrap();
    let mut l_col_major = vec![Expr::Const(0.0); M * M];
    for j in 0..M {
        for i in j..M {
            l_col_major[i + M * j] = l_packed[packed_lower_idx(i, j)].clone();
        }
    }
    let f = b
        .mat_mul(M, M, 1, [true, true], &l_col_major, &z_slots)
        .unwrap();

    for i in 0..N {
        let eta = b
            .bind(&Expr::Bin(
                BinOp::Add,
                Arc::new(mu.clone()),
                Arc::new(f[loc[i]].clone()),
            ))
            .unwrap();
        let rate = b.bind(&Expr::Un(UnOp::Exp, Arc::new(eta))).unwrap();
        b.add_factor(&FactorKind::Poisson { k: y[i] }, &[rate])
            .unwrap();
    }
    Arc::new(b.finish().unwrap())
}

// ============================================================================
// Parity & Micro-Benchmarks
// ============================================================================

fn check_parity(name: &str, density: &CompiledDensity) -> (f64, f64, f64) {
    let dim = density.dim();
    let mut rng = Substream::new(9999, PhaseDomain::Pilot, 0, 0);
    let mut sc1 = DensityScratch::default();
    let mut sc4 = DensityScratch4Wide::default();
    let mut max_lp_err = 0.0_f64;
    let mut max_grad_err = 0.0_f64;
    let mut max_grad_inf_err = 0.0_f64;

    let mut theta4 = vec![[0.0_f64; 4]; dim];
    let mut grad4 = vec![[0.0_f64; 4]; dim];
    let mut theta1 = vec![0.0_f64; dim];
    let mut grad1 = vec![0.0_f64; dim];

    for _ in 0..20 {
        for j in 0..dim {
            for w in 0..4 {
                theta4[j][w] = 0.35 * rng.normal_f64();
            }
        }
        let lp4 = density.log_density_grad_4wide(&theta4, &mut grad4, &mut sc4);
        let lp4_only = density.log_density_4wide(&theta4, &mut sc4);
        for w in 0..4 {
            for j in 0..dim {
                theta1[j] = theta4[j][w];
            }
            let lp1 = density.log_density_grad(&theta1, &mut grad1, &mut sc1);
            let lp_scale = lp1.abs().max(1.0);
            let err_lp = (lp4[w] - lp1).abs() / lp_scale;
            let err_lp_only = (lp4_only[w] - lp1).abs() / lp_scale;
            max_lp_err = max_lp_err.max(err_lp).max(err_lp_only);
            let g_inf = grad1.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for j in 0..dim {
                let diff = (grad4[j][w] - grad1[j]).abs();
                let g_scale = grad1[j].abs().max(1.0);
                max_grad_err = max_grad_err.max(diff / g_scale);
                max_grad_inf_err = max_grad_inf_err.max(diff / g_inf);
            }
        }
    }
    assert!(
        max_lp_err <= 1e-12 && max_grad_inf_err <= 1e-12,
        "{name} parity FAILED: max_lp_err={max_lp_err:.3e}, max_grad_err={max_grad_err:.3e}, max_grad_inf_err={max_grad_inf_err:.3e}"
    );
    (max_lp_err, max_grad_err, max_grad_inf_err)
}

fn microbench_eval_vg(density: &CompiledDensity) -> (f64, f64) {
    let dim = density.dim();
    let mut rng = Substream::new(7777, PhaseDomain::Pilot, 0, 0);
    let mut theta4 = vec![[0.0_f64; 4]; dim];
    let mut grad4 = vec![[0.0_f64; 4]; dim];
    let mut thetas1: [Vec<f64>; 4] = core::array::from_fn(|_| vec![0.0_f64; dim]);
    let mut grads1: [Vec<f64>; 4] = core::array::from_fn(|_| vec![0.0_f64; dim]);
    for j in 0..dim {
        for w in 0..4 {
            let v = 0.25 * rng.normal_f64();
            theta4[j][w] = v;
            thetas1[w][j] = v;
        }
    }

    let mut sc1 = DensityScratch::default();
    let mut sc4 = DensityScratch4Wide::default();

    let t0 = Instant::now();
    for _ in 0..20 {
        for w in 0..4 {
            black_box(density.log_density_grad(&thetas1[w], &mut grads1[w], &mut sc1));
        }
    }
    let dt_20 = t0.elapsed().as_secs_f64().max(1e-6);
    let iters = ((0.06 / dt_20) * 20.0).round().clamp(50.0, 200_000.0) as usize;

    for _ in 0..20 {
        black_box(density.log_density_grad_4wide(&theta4, &mut grad4, &mut sc4));
    }

    let mut ns_scalar_trials = Vec::with_capacity(5);
    let mut ns_4wide_trials = Vec::with_capacity(5);

    for _ in 0..5 {
        let t_s = Instant::now();
        for _ in 0..iters {
            for w in 0..4 {
                black_box(density.log_density_grad(
                    black_box(&thetas1[w]),
                    black_box(&mut grads1[w]),
                    &mut sc1,
                ));
            }
        }
        ns_scalar_trials.push(t_s.elapsed().as_nanos() as f64 / (iters as f64));

        let t_w = Instant::now();
        for _ in 0..iters {
            black_box(density.log_density_grad_4wide(
                black_box(&theta4),
                black_box(&mut grad4),
                &mut sc4,
            ));
        }
        ns_4wide_trials.push(t_w.elapsed().as_nanos() as f64 / (iters as f64));
    }

    (
        median(&mut ns_scalar_trials).unwrap_or(f64::NAN),
        median(&mut ns_4wide_trials).unwrap_or(f64::NAN),
    )
}

fn microbench_vmath_saturation() {
    let n = 5000_usize;
    let x1: Vec<f64> = (0..n)
        .map(|i| -2.0 + 4.0 * (i as f64) / (n as f64))
        .collect();
    let x4: Vec<f64> = (0..4 * n)
        .map(|i| -2.0 + 4.0 * ((i / 4) as f64) / (n as f64))
        .collect();
    let mut out1 = vec![0.0_f64; n];
    let mut sig1 = vec![0.0_f64; n];
    let mut out4 = vec![0.0_f64; 4 * n];
    let mut sig4 = vec![0.0_f64; 4 * n];

    let iters = 2000_usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        for _ in 0..4 {
            vmath::softplus(black_box(&x1), black_box(&mut out1), black_box(&mut sig1));
        }
    }
    let sp_4x = t0.elapsed().as_nanos() as f64 / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        vmath::softplus(black_box(&x4), black_box(&mut out4), black_box(&mut sig4));
    }
    let sp_1x4 = t1.elapsed().as_nanos() as f64 / (iters as f64);

    let t2 = Instant::now();
    for _ in 0..iters {
        for _ in 0..4 {
            vmath::exp(black_box(&x1), black_box(&mut out1));
        }
    }
    let exp_4x = t2.elapsed().as_nanos() as f64 / (iters as f64);

    let t3 = Instant::now();
    for _ in 0..iters {
        vmath::exp(black_box(&x4), black_box(&mut out4));
    }
    let exp_1x4 = t3.elapsed().as_nanos() as f64 / (iters as f64);

    println!(
        "vmath saturation micro-bench (N=5000): softplus 4x5000={sp_4x:.0} ns vs 1x20000={sp_1x4:.0} ns ({:.2}x) | exp 4x5000={exp_4x:.0} ns vs 1x20000={exp_1x4:.0} ns ({:.2}x)",
        sp_4x / sp_1x4,
        exp_4x / exp_1x4
    );
}

// ============================================================================
// Diagnostics & Paired Run Metrics
// ============================================================================

#[derive(Clone, Debug)]
struct RunMetrics {
    wall_s: f64,
    evals_per_s: f64,
    min_ess_bulk: f64,
    min_ess_tail: f64,
    min_ess_bulk_per_s: f64,
    min_ess_tail_per_s: f64,
    max_rhat: f64,
    divergences: u64,
    param_means: Vec<f64>,
    param_sds: Vec<f64>,
}

fn compute_metrics(
    dim: usize,
    n_draws: usize,
    chains: &[MamsChainOutput],
    wall_s: f64,
) -> RunMetrics {
    let n_chains = chains.len();
    let total_evals: u64 = chains.iter().map(|c| c.eval_count).sum();
    let divergences: u64 = chains.iter().map(|c| c.n_divergent).sum();

    let mut col_major = vec![0.0_f64; n_draws * n_chains * dim];
    for p in 0..dim {
        let p_base = p * n_draws * n_chains;
        for (c, ch) in chains.iter().enumerate() {
            let dst = &mut col_major[p_base + c * n_draws..p_base + (c + 1) * n_draws];
            for d in 0..n_draws {
                dst[d] = ch.draws[d * dim + p];
            }
        }
    }

    let mut min_ess_bulk = f64::INFINITY;
    let mut min_ess_tail = f64::INFINITY;
    let mut max_rhat = f64::NEG_INFINITY;
    let mut param_means = vec![0.0_f64; dim];
    let mut param_sds = vec![0.0_f64; dim];
    let total_n = (n_draws * n_chains) as f64;

    for p in 0..dim {
        let p_base = p * n_draws * n_chains;
        let slices: Vec<&[f64]> = (0..n_chains)
            .map(|c| &col_major[p_base + c * n_draws..p_base + (c + 1) * n_draws])
            .collect();
        let rhat = rank_split_rhat(&slices).value;
        let ess = bulk_tail_ess(&slices);
        if rhat.is_finite() {
            max_rhat = max_rhat.max(rhat);
        }
        if ess.ess_bulk.is_finite() {
            min_ess_bulk = min_ess_bulk.min(ess.ess_bulk);
        }
        if ess.ess_tail.is_finite() {
            min_ess_tail = min_ess_tail.min(ess.ess_tail);
        }
        let all = &col_major[p_base..p_base + n_draws * n_chains];
        let mean = all.iter().sum::<f64>() / total_n;
        let var = all.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (total_n - 1.0);
        param_means[p] = mean;
        param_sds[p] = var.max(0.0).sqrt();
    }

    RunMetrics {
        wall_s,
        evals_per_s: (total_evals as f64) / wall_s.max(1e-9),
        min_ess_bulk,
        min_ess_tail,
        min_ess_bulk_per_s: min_ess_bulk / wall_s.max(1e-9),
        min_ess_tail_per_s: min_ess_tail / wall_s.max(1e-9),
        max_rhat,
        divergences,
        param_means,
        param_sds,
    }
}

fn default_init(dim: usize, seed: u64, chain_id: u32) -> Vec<f64> {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, u64::MAX - 1);
    let mut init = vec![0.0_f64; dim];
    rng.fill_normal_f64(&mut init);
    for v in &mut init {
        *v *= 0.25;
    }
    init
}

fn run_scalar_seq(
    density: &Arc<CompiledDensity>,
    config: &MamsConfig,
    seed: u64,
    n_chains: usize,
) -> (Vec<MamsChainOutput>, f64) {
    let dim = density.dim();
    let inits: Vec<Vec<f64>> = (0..n_chains)
        .map(|c| default_init(dim, seed, c as u32))
        .collect();
    let mut eval = CompiledEval::new(Arc::clone(density));
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(n_chains);
    for c in 0..n_chains {
        out.push(run_mams_chain(&mut eval, &inits[c], config, seed, c as u32).unwrap());
    }
    (out, t0.elapsed().as_secs_f64())
}

fn run_lockstep4_seq(
    density: &Arc<CompiledDensity>,
    config: &MamsConfig,
    seed: u64,
) -> (Vec<MamsChainOutput>, f64) {
    let dim = density.dim();
    let inits: [Vec<f64>; 4] = core::array::from_fn(|c| default_init(dim, seed, c as u32));
    let refs: [&[f64]; 4] = [&inits[0], &inits[1], &inits[2], &inits[3]];
    let mut eval = CompiledEval::new(Arc::clone(density));
    let t0 = Instant::now();
    let out = run_mams_lockstep4(&mut eval, refs, config, seed, [0, 1, 2, 3]).unwrap();
    (out.into_iter().collect(), t0.elapsed().as_secs_f64())
}

fn run_scalar_par(
    pool: &rayon::ThreadPool,
    density: &Arc<CompiledDensity>,
    config: &MamsConfig,
    seed: u64,
    n_chains: usize,
) -> (Vec<MamsChainOutput>, f64) {
    let dim = density.dim();
    let inits: Vec<Vec<f64>> = (0..n_chains)
        .map(|c| default_init(dim, seed, c as u32))
        .collect();
    let t0 = Instant::now();
    let out: Vec<MamsChainOutput> = pool.install(|| {
        (0..n_chains)
            .into_par_iter()
            .map(|c| {
                let mut eval = CompiledEval::new(Arc::clone(density));
                run_mams_chain(&mut eval, &inits[c], config, seed, c as u32).unwrap()
            })
            .collect()
    });
    (out, t0.elapsed().as_secs_f64())
}

fn run_lockstep4_par16(
    pool: &rayon::ThreadPool,
    density: &Arc<CompiledDensity>,
    config: &MamsConfig,
    seed: u64,
) -> (Vec<MamsChainOutput>, f64) {
    let dim = density.dim();
    let inits: Vec<Vec<f64>> = (0..16).map(|c| default_init(dim, seed, c as u32)).collect();
    let t0 = Instant::now();
    let batches: Vec<[MamsChainOutput; 4]> = pool.install(|| {
        (0..4_usize)
            .into_par_iter()
            .map(|b| {
                let base = b * 4;
                let refs: [&[f64]; 4] = [
                    &inits[base],
                    &inits[base + 1],
                    &inits[base + 2],
                    &inits[base + 3],
                ];
                let ids = [
                    base as u32,
                    (base + 1) as u32,
                    (base + 2) as u32,
                    (base + 3) as u32,
                ];
                let mut eval = CompiledEval::new(Arc::clone(density));
                run_mams_lockstep4(&mut eval, refs, config, seed, ids).unwrap()
            })
            .collect()
    });
    let flat: Vec<MamsChainOutput> = batches.into_iter().flatten().collect();
    (flat, t0.elapsed().as_secs_f64())
}

fn max_z_mean_pair(a: &RunMetrics, b: &RunMetrics) -> f64 {
    let mut mx = 0.0_f64;
    for p in 0..a.param_means.len() {
        let sd = b.param_sds[p].max(1e-9);
        let z = (a.param_means[p] - b.param_means[p]).abs() / sd;
        if z > mx {
            mx = z;
        }
    }
    mx
}

fn pooled_max_z_mean(a_runs: &[RunMetrics], b_runs: &[RunMetrics]) -> f64 {
    let dim = a_runs[0].param_means.len();
    let s = a_runs.len() as f64;
    let mut mx = 0.0_f64;
    for p in 0..dim {
        let ma: f64 = a_runs.iter().map(|r| r.param_means[p]).sum::<f64>() / s;
        let mb: f64 = b_runs.iter().map(|r| r.param_means[p]).sum::<f64>() / s;
        let sb: f64 = b_runs.iter().map(|r| r.param_sds[p]).sum::<f64>() / s;
        let z = (ma - mb).abs() / sb.max(1e-9);
        if z > mx {
            mx = z;
        }
    }
    mx
}

fn summarize_regime(
    model: &str,
    regime: &str,
    scalar_runs: &[RunMetrics],
    lock_runs: &[RunMetrics],
) {
    let mut s_wall: Vec<f64> = scalar_runs.iter().map(|r| r.wall_s).collect();
    let mut l_wall: Vec<f64> = lock_runs.iter().map(|r| r.wall_s).collect();
    let mut s_evps: Vec<f64> = scalar_runs.iter().map(|r| r.evals_per_s).collect();
    let mut l_evps: Vec<f64> = lock_runs.iter().map(|r| r.evals_per_s).collect();
    let mut s_eb: Vec<f64> = scalar_runs.iter().map(|r| r.min_ess_bulk).collect();
    let mut l_eb: Vec<f64> = lock_runs.iter().map(|r| r.min_ess_bulk).collect();
    let mut s_et: Vec<f64> = scalar_runs.iter().map(|r| r.min_ess_tail).collect();
    let mut l_et: Vec<f64> = lock_runs.iter().map(|r| r.min_ess_tail).collect();
    let mut s_ebps: Vec<f64> = scalar_runs.iter().map(|r| r.min_ess_bulk_per_s).collect();
    let mut l_ebps: Vec<f64> = lock_runs.iter().map(|r| r.min_ess_bulk_per_s).collect();
    let mut s_etps: Vec<f64> = scalar_runs.iter().map(|r| r.min_ess_tail_per_s).collect();
    let mut l_etps: Vec<f64> = lock_runs.iter().map(|r| r.min_ess_tail_per_s).collect();
    let mut s_rhat: Vec<f64> = scalar_runs.iter().map(|r| r.max_rhat).collect();
    let mut l_rhat: Vec<f64> = lock_runs.iter().map(|r| r.max_rhat).collect();
    let s_divs: u64 = scalar_runs.iter().map(|r| r.divergences).sum();
    let l_divs: u64 = lock_runs.iter().map(|r| r.divergences).sum();

    let mut paired_bulk_speedup: Vec<f64> = lock_runs
        .iter()
        .zip(scalar_runs)
        .map(|(l, s)| l.min_ess_bulk_per_s / s.min_ess_bulk_per_s.max(1e-9))
        .collect();
    let mut paired_tail_speedup: Vec<f64> = lock_runs
        .iter()
        .zip(scalar_runs)
        .map(|(l, s)| l.min_ess_tail_per_s / s.min_ess_tail_per_s.max(1e-9))
        .collect();
    let mut paired_wall_speedup: Vec<f64> = lock_runs
        .iter()
        .zip(scalar_runs)
        .map(|(l, s)| s.wall_s / l.wall_s.max(1e-9))
        .collect();
    let mut per_seed_z: Vec<f64> = lock_runs
        .iter()
        .zip(scalar_runs)
        .map(|(l, s)| max_z_mean_pair(l, s))
        .collect();

    let pooled_z = pooled_max_z_mean(lock_runs, scalar_runs);
    let med_s_wall = median(&mut s_wall).unwrap_or(f64::NAN);
    let med_l_wall = median(&mut l_wall).unwrap_or(f64::NAN);
    let med_s_evps = median(&mut s_evps).unwrap_or(f64::NAN);
    let med_l_evps = median(&mut l_evps).unwrap_or(f64::NAN);
    let med_s_eb = median(&mut s_eb).unwrap_or(f64::NAN);
    let med_l_eb = median(&mut l_eb).unwrap_or(f64::NAN);
    let med_s_et = median(&mut s_et).unwrap_or(f64::NAN);
    let med_l_et = median(&mut l_et).unwrap_or(f64::NAN);
    let med_s_ebps = median(&mut s_ebps).unwrap_or(f64::NAN);
    let med_l_ebps = median(&mut l_ebps).unwrap_or(f64::NAN);
    let med_s_etps = median(&mut s_etps).unwrap_or(f64::NAN);
    let med_l_etps = median(&mut l_etps).unwrap_or(f64::NAN);
    let med_s_rhat = median(&mut s_rhat).unwrap_or(f64::NAN);
    let med_l_rhat = median(&mut l_rhat).unwrap_or(f64::NAN);
    let med_bulk_sp = median(&mut paired_bulk_speedup).unwrap_or(f64::NAN);
    let med_tail_sp = median(&mut paired_tail_speedup).unwrap_or(f64::NAN);
    let med_wall_sp = median(&mut paired_wall_speedup).unwrap_or(f64::NAN);
    let med_z = median(&mut per_seed_z).unwrap_or(f64::NAN);

    println!(
        "| {model:<16} | {regime:<12} | Scalar   | {med_s_wall:7.4} | {med_s_evps:9.0} | {med_s_eb:7.0} | {med_s_et:7.0} | {med_s_ebps:9.0} | {med_s_etps:9.0} | {med_s_rhat:6.4} | {s_divs:4} |    -   |    -   |"
    );
    println!(
        "| {model:<16} | {regime:<12} | Lockstep | {med_l_wall:7.4} | {med_l_evps:9.0} | {med_l_eb:7.0} | {med_l_et:7.0} | {med_l_ebps:9.0} | {med_l_etps:9.0} | {med_l_rhat:6.4} | {l_divs:4} | {med_z:6.4} | {pooled_z:6.4} |"
    );
    println!(
        "| {model:<16} | {regime:<12} | SPEEDUP  | {med_wall_sp:6.2}x | {:8.2}x |    -    |    -    | {med_bulk_sp:8.2}x | {med_tail_sp:8.2}x |   -    |   -  |   -    |   -    |",
        med_l_evps / med_s_evps.max(1e-9),
    );
}

fn main() {
    println!("=== Numenomics #392 Part 1: CPU Lockstep W=4 AVX2 Adjusted MAMS Ablation ===");
    #[cfg(target_arch = "x86_64")]
    println!(
        "x86_64 features: avx2={}, fma={}, avx512f={}",
        std::is_x86_feature_detected!("avx2"),
        std::is_x86_feature_detected!("fma"),
        std::is_x86_feature_detected!("avx512f"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    println!("target_arch: {}", std::env::consts::ARCH);

    microbench_vmath_saturation();
    println!();

    let models: Vec<(&str, Arc<CompiledDensity>)> = vec![
        ("M1_Logistic", build_m1_logistic()),
        ("M2_HierNormal", build_m2_hierarchical_normal()),
        ("M3_LinReg", build_m3_linear_regression()),
        ("M4_PoissonGP", build_m4_poisson_gp()),
    ];

    println!("--- CompiledDensity Structure & Parity Verification ---");
    for (name, d) in &models {
        println!("{name}: {}", d.structure_summary());
        let (lp_err, g_err, g_inf_err) = check_parity(name, d);
        println!(
            "  parity: max_rel_lp_err={lp_err:.3e}, max_coord_grad_err={g_err:.3e}, max_inf_grad_err={g_inf_err:.3e}"
        );
    }

    println!("\n--- Raw Kernel Micro-Benchmark (`eval_vg_4wide` vs `4 x eval_vg_scalar`) ---");
    println!(
        "| Model            | Dim | 4x Scalar (ns) | W=4 Lockstep (ns) | Kernel Speedup | Scalar evals/s | Lockstep evals/s |"
    );
    println!(
        "|------------------|-----|----------------|-------------------|----------------|----------------|------------------|"
    );
    for (name, d) in &models {
        let (ns_s, ns_w) = microbench_eval_vg(d);
        let sp = ns_s / ns_w;
        let ev_s = 4.0e9 / ns_s;
        let ev_w = 4.0e9 / ns_w;
        println!(
            "| {name:<16} | {:3} | {ns_s:14.0} | {ns_w:17.0} | {sp:13.2}x | {ev_s:14.0} | {ev_w:16.0} |",
            d.dim()
        );
    }

    let config = MamsConfig {
        n_warmup: 500,
        n_draws: 1000,
        target_accept: 0.75,
        n_leapfrog_steps: 0,
        refresh_rate: 0.0,
        adapt_scales: true,
    };

    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    println!("\n--- Paired S=5 Seed End-to-End MAMS Ablation (n_warmup=500, n_draws=1000) ---");
    println!(
        "| Model            | Regime       | Variant  | Wall(s) | Evals/s   | MinESSB | MinESST | ESSB/s    | ESST/s    | MaxRh  | Divs | MedZ   | PoolZ  |"
    );
    println!(
        "|------------------|--------------|----------|---------|-----------|---------|---------|-----------|-----------|--------|------|--------|--------|"
    );

    for (name, d) in &models {
        let dim = d.dim();

        let mut a_scalar = Vec::with_capacity(SEEDS.len());
        let mut a_lock = Vec::with_capacity(SEEDS.len());
        let mut b_scalar = Vec::with_capacity(SEEDS.len());
        let mut b_lock = Vec::with_capacity(SEEDS.len());
        let mut c_scalar = Vec::with_capacity(SEEDS.len());
        let mut c_lock = Vec::with_capacity(SEEDS.len());

        for &seed in &SEEDS {
            let (cs, ts) = run_scalar_seq(d, &config, seed, 4);
            a_scalar.push(compute_metrics(dim, config.n_draws, &cs, ts));
            let (cl, tl) = run_lockstep4_seq(d, &config, seed);
            a_lock.push(compute_metrics(dim, config.n_draws, &cl, tl));

            let (cs_b, ts_b) = run_scalar_par(&pool4, d, &config, seed, 4);
            b_scalar.push(compute_metrics(dim, config.n_draws, &cs_b, ts_b));
            let (cl_b, tl_b) = run_lockstep4_seq(d, &config, seed);
            b_lock.push(compute_metrics(dim, config.n_draws, &cl_b, tl_b));

            let (cs_c, ts_c) = run_scalar_par(&pool4, d, &config, seed, 16);
            c_scalar.push(compute_metrics(dim, config.n_draws, &cs_c, ts_c));
            let (cl_c, tl_c) = run_lockstep4_par16(&pool4, d, &config, seed);
            c_lock.push(compute_metrics(dim, config.n_draws, &cl_c, tl_c));
        }

        summarize_regime(name, "A:cpu1_4ch", &a_scalar, &a_lock);
        summarize_regime(name, "B:cpu4_4ch", &b_scalar, &b_lock);
        summarize_regime(name, "C:cpu4_16ch", &c_scalar, &c_lock);
    }
}
