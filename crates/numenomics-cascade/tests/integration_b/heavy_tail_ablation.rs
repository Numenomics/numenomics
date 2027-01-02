//! Paired ablation & regression suite for Cascade v0.8.0 heavy-tail routing
//! (`ChartScale` + affine radial score probe + `FrozenStudentImh` + periodic rescue).
//!
//! - `heavy_tail_routing_and_trap_regression`: fast 1-seed regression check across
//!   elliptical Student-`t`, multimodal `t_3` mixture, tail traps, and curved/high-`d` targets.
//! - `heavy_tail_paired_ablation_8_seeds` (`#[ignore]`): full 8-seed (`0..8`, `4x1000` draws,
//!   `max_evals = 200_000`) Arm A (non-IMH baseline) vs Arm F (automatic Cascade v0.8.0)
//!   benchmark printing a Markdown report.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_pass_by_value,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::sync::Arc;

use numenomics_cascade::cascade::engine::{CascadeConfig, CascadeKernel, run_cascade};
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_core::special::{lgamma, log_sum_exp};

/// Exact marginal reference stats on coordinate 0 (where analytically known).
#[derive(Clone, Copy)]
struct RefStats {
    med0: f64,
    iqr0: f64,
    q99_abs_dev: f64,
}

enum TargetCategory {
    EllipticalStudentT,
    MultimodalStudentT,
    TailTrap,
    Regression,
}

struct BenchCase {
    name: &'static str,
    category: TargetCategory,
    expect_imh: bool,
    arm_a_kernel: CascadeKernel,
    max_evals_override: Option<usize>,
    ref_stats: Option<RefStats>,
    mix_centers: Option<Vec<Vec<f64>>>,
    mix_weights: Option<Vec<f64>>,
    target: Arc<dyn Target + Send + Sync>,
}

/// AR(1) elliptical Student-`t` (`Sigma_ij = rho^|i-j|`, matching `ExactHeavyTailStudentT`).
fn ar1_student_t(d: usize, nu: f64, rho: f64) -> Arc<dyn Target + Send + Sync> {
    // Closed-form inverse of AR(1) correlation matrix:
    // prec_00 = prec_{d-1,d-1} = 1 / (1 - rho^2),
    // prec_{ii} = (1 + rho^2) / (1 - rho^2) for 0 < i < d-1,
    // prec_{i,i+1} = prec_{i+1,i} = -rho / (1 - rho^2).
    let inv_omr2 = 1.0 / (1.0 - rho * rho);
    let diag_mid = (1.0 + rho * rho) * inv_omr2;
    let off = -rho * inv_omr2;
    let mul_prec = move |x: &[f64], out: &mut [f64]| {
        if d == 1 {
            out[0] = x[0];
            return;
        }
        out[0] = inv_omr2 * x[0] + off * x[1];
        for i in 1..(d - 1) {
            out[i] = off * x[i - 1] + diag_mid * x[i] + off * x[i + 1];
        }
        out[d - 1] = off * x[d - 2] + inv_omr2 * x[d - 1];
    };
    let d_f = d as f64;
    Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut px = vec![0.0; d];
            mul_prec(x, &mut px);
            let q: f64 = x.iter().zip(&px).map(|(a, b)| a * b).sum();
            -0.5 * (nu + d_f) * (q / nu).ln_1p()
        },
        move |x: &[f64], g: &mut [f64]| {
            mul_prec(x, g);
            let q: f64 = x.iter().zip(g.iter()).map(|(a, b)| a * b).sum();
            let factor = -(nu + d_f) / (nu + q);
            for gi in g.iter_mut() {
                *gi *= factor;
            }
            -0.5 * (nu + d_f) * (q / nu).ln_1p()
        },
    ))
}

fn iso_student_t(d: usize, nu: f64) -> Arc<dyn Target + Send + Sync> {
    let d_f = d as f64;
    Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            -0.5 * (nu + d_f) * (r2 / nu).ln_1p()
        },
        move |x: &[f64], g: &mut [f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            let factor = -(nu + d_f) / (nu + r2);
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = factor * xi;
            }
            -0.5 * (nu + d_f) * (r2 / nu).ln_1p()
        },
    ))
}

/// Exact match of `StudentTMixture10DTarget(dim=10, nu=3.0)`.
fn student_t_mix_10d() -> (Arc<dyn Target + Send + Sync>, Vec<Vec<f64>>, Vec<f64>) {
    let d = 10_usize;
    let nu = 3.0_f64;
    let weights = vec![0.45_f64, 0.35, 0.20];
    let log_w: Vec<f64> = weights.iter().map(|w| w.ln()).collect();
    let mut c0 = vec![0.0; d];
    c0[0] = -3.0;
    c0[1] = -3.0;
    let mut c1 = vec![0.0; d];
    c1[0] = 3.0;
    c1[1] = 3.0;
    let mut c2 = vec![0.0; d];
    c2[2] = 3.5;
    c2[3] = -3.5;
    let centers = vec![c0, c1, c2];
    let scale = 0.85_f64;
    let inv_s2 = 1.0 / (scale * scale);
    let centers_lp = centers.clone();
    let log_w_lp = log_w.clone();
    let centers_gr = centers.clone();
    let log_w_gr = log_w;
    let target = Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lps = [0.0; 3];
            for k in 0..3 {
                let q: f64 = x
                    .iter()
                    .zip(&centers_lp[k])
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    * inv_s2;
                lps[k] = log_w_lp[k] - 0.5 * (nu + d as f64) * (q / nu).ln_1p();
            }
            log_sum_exp(&lps)
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lps = [0.0; 3];
            let mut qs = [0.0; 3];
            for k in 0..3 {
                let q: f64 = x
                    .iter()
                    .zip(&centers_gr[k])
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    * inv_s2;
                qs[k] = q;
                lps[k] = log_w_gr[k] - 0.5 * (nu + d as f64) * (q / nu).ln_1p();
            }
            let lse = log_sum_exp(&lps);
            g.fill(0.0);
            for k in 0..3 {
                let resp = (lps[k] - lse).exp();
                let factor = -resp * (nu + d as f64) / (nu + qs[k]) * inv_s2;
                for j in 0..d {
                    g[j] += factor * (x[j] - centers_gr[k][j]);
                }
            }
            lse
        },
    ));
    (target, centers, weights)
}

fn product_t_10d(nu: f64) -> Arc<dyn Target + Send + Sync> {
    let d = 10_usize;
    Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            x.iter()
                .map(|&xi| -0.5 * (nu + 1.0) * (xi * xi / nu).ln_1p())
                .sum()
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for (gi, &xi) in g.iter_mut().zip(x) {
                lp += -0.5 * (nu + 1.0) * (xi * xi / nu).ln_1p();
                *gi = -(nu + 1.0) * xi / (nu + xi * xi);
            }
            lp
        },
    ))
}

/// Deterministic 10x10 orthogonal matrix via chained Givens rotations mixing all coordinates.
fn orthogonal_10x10() -> Vec<Vec<f64>> {
    let d = 10_usize;
    let mut q = vec![vec![0.0; d]; d];
    for i in 0..d {
        q[i][i] = 1.0;
    }
    for pass in 0..3 {
        for i in 0..(d - 1) {
            let j = i + 1;
            let theta = core::f64::consts::FRAC_PI_4 + 0.13 * (i as f64) + 0.27 * (pass as f64);
            let (s, c) = theta.sin_cos();
            for col in 0..d {
                let a = q[i][col];
                let b = q[j][col];
                q[i][col] = c * a - s * b;
                q[j][col] = s * a + c * b;
            }
        }
    }
    q
}

fn rotated_product_t_10d(nu: f64) -> Arc<dyn Target + Send + Sync> {
    let d = 10_usize;
    let q_lp = orthogonal_10x10();
    let q_gr = q_lp.clone();
    Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lp = 0.0;
            for row in &q_lp {
                let y: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                lp += -0.5 * (nu + 1.0) * (y * y / nu).ln_1p();
            }
            lp
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            let mut gy = [0.0; 10];
            for (i, row) in q_gr.iter().enumerate() {
                let y: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                lp += -0.5 * (nu + 1.0) * (y * y / nu).ln_1p();
                gy[i] = -(nu + 1.0) * y / (nu + y * y);
            }
            g.fill(0.0);
            for (i, row) in q_gr.iter().enumerate() {
                for j in 0..d {
                    g[j] += row[j] * gy[i];
                }
            }
            lp
        },
    ))
}

fn hyperbolic_nd(d: usize) -> Arc<dyn Target + Send + Sync> {
    Arc::new(FnTarget::new(
        d,
        |x: &[f64]| -(1.0 + x.iter().map(|v| v * v).sum::<f64>()).sqrt(),
        |x: &[f64], g: &mut [f64]| {
            let s = (1.0 + x.iter().map(|v| v * v).sum::<f64>()).sqrt();
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = -xi / s;
            }
            -s
        },
    ))
}

fn hyperbolic_10d() -> Arc<dyn Target + Send + Sync> {
    hyperbolic_nd(10)
}

/// Contaminated heavy-tail trap: `0.99 * t_3(I_10) + 0.01 * t_3(100^2 I_10)`.
fn contaminated_t3_10d() -> Arc<dyn Target + Send + Sync> {
    let d = 10_usize;
    let nu = 3.0_f64;
    let scale_far = 100.0_f64;
    let inv_s2 = 1.0 / (scale_far * scale_far);
    let lw0 = 0.99_f64.ln();
    let lw1 = 0.01_f64.ln() - (d as f64) * scale_far.ln();
    Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            let lp0 = lw0 - 0.5 * (nu + d as f64) * (r2 / nu).ln_1p();
            let lp1 = lw1 - 0.5 * (nu + d as f64) * (r2 * inv_s2 / nu).ln_1p();
            log_sum_exp(&[lp0, lp1])
        },
        move |x: &[f64], g: &mut [f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            let lp0 = lw0 - 0.5 * (nu + d as f64) * (r2 / nu).ln_1p();
            let lp1 = lw1 - 0.5 * (nu + d as f64) * (r2 * inv_s2 / nu).ln_1p();
            let lse = log_sum_exp(&[lp0, lp1]);
            let resp0 = (lp0 - lse).exp();
            let resp1 = (lp1 - lse).exp();
            let f0 = -resp0 * (nu + d as f64) / (nu + r2);
            let f1 = -resp1 * (nu + d as f64) * inv_s2 / (nu + r2 * inv_s2);
            let factor = f0 + f1;
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = factor * xi;
            }
            lse
        },
    ))
}

fn stretched_exp_10d() -> Arc<dyn Target + Send + Sync> {
    let eps = 1e-4_f64;
    Arc::new(FnTarget::new(
        10,
        move |x: &[f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            -(eps + r2).powf(0.25)
        },
        move |x: &[f64], g: &mut [f64]| {
            let r2: f64 = x.iter().map(|v| v * v).sum();
            let base = eps + r2;
            let val = -base.powf(0.25);
            let factor = -0.5 * base.powf(-0.75);
            for (gi, &xi) in g.iter_mut().zip(x) {
                *gi = factor * xi;
            }
            val
        },
    ))
}

fn banana_4d() -> Arc<dyn Target + Send + Sync> {
    let b = 0.03_f64;
    let s0 = 10.0_f64;
    Arc::new(FnTarget::new(
        4,
        move |x: &[f64]| {
            let y1 = x[1] - b * (x[0] * x[0] - 100.0);
            -0.5 * (x[0] * x[0] / (s0 * s0) + y1 * y1 + x[2] * x[2] + x[3] * x[3])
        },
        move |x: &[f64], g: &mut [f64]| {
            let y1 = x[1] - b * (x[0] * x[0] - 100.0);
            g[0] = -x[0] / (s0 * s0) + 2.0 * b * x[0] * y1;
            g[1] = -y1;
            g[2] = -x[2];
            g[3] = -x[3];
            -0.5 * (x[0] * x[0] / (s0 * s0) + y1 * y1 + x[2] * x[2] + x[3] * x[3])
        },
    ))
}

fn neals_funnel_10d() -> Arc<dyn Target + Send + Sync> {
    let d = 10_usize;
    let m = (d - 1) as f64;
    Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            let v = x[0];
            let inv_var = (-v).exp();
            let s2: f64 = x[1..].iter().map(|xi| xi * xi).sum();
            -0.5 * v * v / 9.0 - 0.5 * m * v - 0.5 * s2 * inv_var
        },
        move |x: &[f64], g: &mut [f64]| {
            let v = x[0];
            let inv_var = (-v).exp();
            let s2: f64 = x[1..].iter().map(|xi| xi * xi).sum();
            g[0] = -v / 9.0 - 0.5 * m + 0.5 * s2 * inv_var;
            for i in 1..d {
                g[i] = -x[i] * inv_var;
            }
            -0.5 * v * v / 9.0 - 0.5 * m * v - 0.5 * s2 * inv_var
        },
    ))
}

fn diag_gaussian(scales: Vec<f64>) -> Arc<dyn Target + Send + Sync> {
    let d = scales.len();
    let inv_vars_lp: Vec<f64> = scales.iter().map(|s| 1.0 / (s * s)).collect();
    let inv_vars_gr = inv_vars_lp.clone();
    Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            -0.5 * x
                .iter()
                .zip(&inv_vars_lp)
                .map(|(xi, iv)| xi * xi * iv)
                .sum::<f64>()
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            for ((gi, &xi), &iv) in g.iter_mut().zip(x).zip(&inv_vars_gr) {
                lp += -0.5 * xi * xi * iv;
                *gi = -xi * iv;
            }
            lp
        },
    ))
}

/// 2D product-`t_nu` rotated by 45 degrees.
fn rotated_product_t_2d_45(nu: f64) -> Arc<dyn Target + Send + Sync> {
    let s = core::f64::consts::FRAC_1_SQRT_2;
    Arc::new(FnTarget::new(
        2,
        move |x: &[f64]| {
            let y0 = s * (x[0] + x[1]);
            let y1 = s * (-x[0] + x[1]);
            -0.5 * (nu + 1.0) * ((y0 * y0 / nu).ln_1p() + (y1 * y1 / nu).ln_1p())
        },
        move |x: &[f64], g: &mut [f64]| {
            let y0 = s * (x[0] + x[1]);
            let y1 = s * (-x[0] + x[1]);
            let gy0 = -(nu + 1.0) * y0 / (nu + y0 * y0);
            let gy1 = -(nu + 1.0) * y1 / (nu + y1 * y1);
            g[0] = s * (gy0 - gy1);
            g[1] = s * (gy0 + gy1);
            -0.5 * (nu + 1.0) * ((y0 * y0 / nu).ln_1p() + (y1 * y1 / nu).ln_1p())
        },
    ))
}

/// 4D product-`t_nu` rotated by the normalized 4x4 Hadamard matrix `H_4 / 2`.
fn hadamard_product_t_4d(nu: f64) -> Arc<dyn Target + Send + Sync> {
    const H: [[f64; 4]; 4] = [
        [0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ];
    Arc::new(FnTarget::new(
        4,
        move |x: &[f64]| {
            let mut lp = 0.0;
            for row in &H {
                let y: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                lp += -0.5 * (nu + 1.0) * (y * y / nu).ln_1p();
            }
            lp
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            let mut gy = [0.0; 4];
            for (i, row) in H.iter().enumerate() {
                let y: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                lp += -0.5 * (nu + 1.0) * (y * y / nu).ln_1p();
                gy[i] = -(nu + 1.0) * y / (nu + y * y);
            }
            g.fill(0.0);
            for (i, row) in H.iter().enumerate() {
                for j in 0..4 {
                    g[j] += row[j] * gy[i];
                }
            }
            lp
        },
    ))
}

/// Partial heavy-tail trap: `x[1] ~ t_{nu_1}` independent of `(d - 1)`-D elliptical `t_{nu_rest}`.
fn mixed_partial_heavy_tail(d: usize, nu_1: f64, nu_rest: f64) -> Arc<dyn Target + Send + Sync> {
    let rest_d = (d - 1) as f64;
    Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            let lp1 = -0.5 * (nu_1 + 1.0) * (x[1] * x[1] / nu_1).ln_1p();
            let r2_rest: f64 = x
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != 1)
                .map(|(_, &v)| v * v)
                .sum();
            let lp_rest = -0.5 * (nu_rest + rest_d) * (r2_rest / nu_rest).ln_1p();
            lp1 + lp_rest
        },
        move |x: &[f64], g: &mut [f64]| {
            let lp1 = -0.5 * (nu_1 + 1.0) * (x[1] * x[1] / nu_1).ln_1p();
            let r2_rest: f64 = x
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != 1)
                .map(|(_, &v)| v * v)
                .sum();
            let lp_rest = -0.5 * (nu_rest + rest_d) * (r2_rest / nu_rest).ln_1p();
            let f_rest = -(nu_rest + rest_d) / (nu_rest + r2_rest);
            for (i, (gi, &xi)) in g.iter_mut().zip(x).enumerate() {
                if i == 1 {
                    *gi = -(nu_1 + 1.0) * xi / (nu_1 + xi * xi);
                } else {
                    *gi = f_rest * xi;
                }
            }
            lp1 + lp_rest
        },
    ))
}

/// Symmetric 2-mode 4D `t_3` mixture at `(-3, 0, 0, 0)` and `(+3, 0, 0, 0)` (exercises symmetry folding).
fn symmetric_2mode_t3_4d() -> (Arc<dyn Target + Send + Sync>, Vec<Vec<f64>>, Vec<f64>) {
    let d = 4_usize;
    let nu = 3.0_f64;
    let weights = vec![0.5_f64, 0.5];
    let centers = vec![vec![-3.0, 0.0, 0.0, 0.0], vec![3.0, 0.0, 0.0, 0.0]];
    let scale = 0.85_f64;
    let inv_s2 = 1.0 / (scale * scale);
    let centers_lp = centers.clone();
    let centers_gr = centers.clone();
    let target = Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lps = [0.0; 2];
            for k in 0..2 {
                let q: f64 = x
                    .iter()
                    .zip(&centers_lp[k])
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    * inv_s2;
                lps[k] = (0.5_f64).ln() - 0.5 * (nu + d as f64) * (q / nu).ln_1p();
            }
            log_sum_exp(&lps)
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lps = [0.0; 2];
            let mut qs = [0.0; 2];
            for k in 0..2 {
                let q: f64 = x
                    .iter()
                    .zip(&centers_gr[k])
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    * inv_s2;
                qs[k] = q;
                lps[k] = (0.5_f64).ln() - 0.5 * (nu + d as f64) * (q / nu).ln_1p();
            }
            let lse = log_sum_exp(&lps);
            g.fill(0.0);
            for k in 0..2 {
                let resp = (lps[k] - lse).exp();
                let factor = -resp * (nu + d as f64) / (nu + qs[k]) * inv_s2;
                for j in 0..d {
                    g[j] += factor * (x[j] - centers_gr[k][j]);
                }
            }
            lse
        },
    ));
    (target, centers, weights)
}

/// Heterogeneous-`nu` & heterogeneous-scale 2-mode 4D Student-`t` mixture:
/// mode 0 is `t_5` with scale `1.0` at `(-4.5, 0, 0, 0)`, mode 1 is `t_1.5` with scale `2.5`
/// at `(+10.5, 0, 0, 0)`, exact equal weights `[0.5, 0.5]`.
fn heterogeneous_2mode_t_4d() -> (Arc<dyn Target + Send + Sync>, Vec<Vec<f64>>, Vec<f64>) {
    let d = 4_usize;
    let d_f = d as f64;
    let nus = [5.0_f64, 1.5_f64];
    let scales = [1.0_f64, 2.5_f64];
    let weights = vec![0.5_f64, 0.5_f64];
    let centers = vec![vec![-4.5, 0.0, 0.0, 0.0], vec![10.5, 0.0, 0.0, 0.0]];
    let log_consts: [f64; 2] = core::array::from_fn(|k| {
        let nu = nus[k];
        let s = scales[k];
        weights[k].ln() + lgamma(0.5 * (nu + d_f))
            - lgamma(0.5 * nu)
            - 0.5 * d_f * (nu * core::f64::consts::PI).ln()
            - d_f * s.ln()
    });
    let inv_s2 = [1.0 / (scales[0] * scales[0]), 1.0 / (scales[1] * scales[1])];
    let centers_lp = centers.clone();
    let centers_gr = centers.clone();
    let target = Arc::new(FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lps = [0.0; 2];
            for k in 0..2 {
                let q: f64 = x
                    .iter()
                    .zip(&centers_lp[k])
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    * inv_s2[k];
                lps[k] = log_consts[k] - 0.5 * (nus[k] + d_f) * (q / nus[k]).ln_1p();
            }
            log_sum_exp(&lps)
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lps = [0.0; 2];
            let mut qs = [0.0; 2];
            for k in 0..2 {
                let q: f64 = x
                    .iter()
                    .zip(&centers_gr[k])
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    * inv_s2[k];
                qs[k] = q;
                lps[k] = log_consts[k] - 0.5 * (nus[k] + d_f) * (q / nus[k]).ln_1p();
            }
            let lse = log_sum_exp(&lps);
            g.fill(0.0);
            for k in 0..2 {
                let resp = (lps[k] - lse).exp();
                let factor = -resp * (nus[k] + d_f) / (nus[k] + qs[k]) * inv_s2[k];
                for j in 0..d {
                    g[j] += factor * (x[j] - centers_gr[k][j]);
                }
            }
            lse
        },
    ));
    (target, centers, weights)
}

/// 4D correlated (`kappa = 100`) main mode + flat high-lapse trap (~1,500 nats below),
/// modeled after Colin Kupitz's issue #90 lapse-trap geometry.
fn correlated_k100_high_lapse_trap_4d() -> Arc<dyn Target + Send + Sync> {
    const H: [[f64; 4]; 4] = [
        [0.5, 0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5, 0.5],
    ];
    // Eigen-scales [1.0, 0.5, 0.2, 0.1] => covariance condition number kappa = 100.
    const INV_VAR: [f64; 4] = [1.0, 4.0, 25.0, 100.0];
    // Flat high-lapse trap along the stiffest eigenvector `6 * H[3] = [3, -3, -3, 3]`:
    // main mode has lp0 ≈ -1800 here while trap peaks at -1500 (genuine local max ~1,500 nats
    // below the main peak at 0).
    const TRAP_CENTER: [f64; 4] = [3.0, -3.0, -3.0, 3.0];
    const TRAP_PEAK: f64 = -1500.0;
    const TRAP_INV_VAR: f64 = 1.0 / 9.0; // flat scale = 3.0
    Arc::new(FnTarget::new(
        4,
        move |x: &[f64]| {
            let mut q = 0.0_f64;
            for i in 0..4 {
                let y: f64 = H[i].iter().zip(x).map(|(a, b)| a * b).sum();
                q += y * y * INV_VAR[i];
            }
            // Mild non-quadratic log term keeps the Hessian non-constant while preserving
            // Gaussian tails and kappa = 100 local conditioning.
            let lp0 = -0.5 * q - 0.1 * q.ln_1p();
            let d2_trap: f64 = x
                .iter()
                .zip(&TRAP_CENTER)
                .map(|(xi, ci)| (xi - ci).powi(2))
                .sum();
            let lp1 = TRAP_PEAK - 0.5 * d2_trap * TRAP_INV_VAR;
            log_sum_exp(&[lp0, lp1])
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut ys = [0.0_f64; 4];
            let mut q = 0.0_f64;
            for i in 0..4 {
                let y: f64 = H[i].iter().zip(x).map(|(a, b)| a * b).sum();
                ys[i] = y;
                q += y * y * INV_VAR[i];
            }
            let lp0 = -0.5 * q - 0.1 * q.ln_1p();
            let d2_trap: f64 = x
                .iter()
                .zip(&TRAP_CENTER)
                .map(|(xi, ci)| (xi - ci).powi(2))
                .sum();
            let lp1 = TRAP_PEAK - 0.5 * d2_trap * TRAP_INV_VAR;
            let lse = log_sum_exp(&[lp0, lp1]);
            let r0 = (lp0 - lse).exp();
            let r1 = (lp1 - lse).exp();
            let f0 = -r0 * (1.0 + 0.2 / (1.0 + q));
            g.fill(0.0);
            for i in 0..4 {
                let gi_y = f0 * ys[i] * INV_VAR[i];
                for j in 0..4 {
                    g[j] += H[i][j] * gi_y;
                }
            }
            for j in 0..4 {
                g[j] += -r1 * TRAP_INV_VAR * (x[j] - TRAP_CENTER[j]);
            }
            lse
        },
    ))
}

fn build_suite() -> Vec<BenchCase> {
    let (mix_t, mix_centers, mix_weights) = student_t_mix_10d();
    let (sym_t, sym_centers, sym_weights) = symmetric_2mode_t3_4d();
    let (het_t, het_centers, het_weights) = heterogeneous_2mode_t_4d();
    let scales_100: Vec<f64> = (0..100)
        .map(|i| 10.0_f64.powf(-1.5 + 3.0 * (i as f64) / 99.0))
        .collect();
    vec![
        // 1. Elliptical Student-t
        BenchCase {
            name: "4D t_1.5 (AR1 rho=0.5)",
            category: TargetCategory::EllipticalStudentT,
            expect_imh: true,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: Some(RefStats {
                med0: 0.0,
                iqr0: 1.74518933,
                q99_abs_dev: 17.82031051,
            }),
            mix_centers: None,
            mix_weights: None,
            target: ar1_student_t(4, 1.5, 0.5),
        },
        BenchCase {
            name: "10D t_3",
            category: TargetCategory::EllipticalStudentT,
            expect_imh: true,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: Some(RefStats {
                med0: 0.0,
                iqr0: 1.52978466,
                q99_abs_dev: 5.84090931,
            }),
            mix_centers: None,
            mix_weights: None,
            target: iso_student_t(10, 3.0),
        },
        BenchCase {
            name: "50D t_3",
            category: TargetCategory::EllipticalStudentT,
            expect_imh: true,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: Some(RefStats {
                med0: 0.0,
                iqr0: 1.52978466,
                q99_abs_dev: 5.84090931,
            }),
            mix_centers: None,
            mix_weights: None,
            target: iso_student_t(50, 3.0),
        },
        BenchCase {
            name: "10D t_8",
            category: TargetCategory::EllipticalStudentT,
            expect_imh: true,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: Some(RefStats {
                med0: 0.0,
                iqr0: 1.41277323,
                q99_abs_dev: 3.35538733,
            }),
            mix_centers: None,
            mix_weights: None,
            target: iso_student_t(10, 8.0),
        },
        BenchCase {
            name: "10D t_30 (near-Gauss)",
            category: TargetCategory::EllipticalStudentT,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: Some(RefStats {
                med0: 0.0,
                iqr0: 1.36551139,
                q99_abs_dev: 2.74999565,
            }),
            mix_centers: None,
            mix_weights: None,
            target: iso_student_t(10, 30.0),
        },
        // 2. Multimodal heavy-tailed
        BenchCase {
            name: "10D 3-mode t_3 mix",
            category: TargetCategory::MultimodalStudentT,
            expect_imh: true,
            arm_a_kernel: CascadeKernel::MultiChartBridge,
            max_evals_override: None,
            ref_stats: Some(RefStats {
                med0: -0.50832066,
                iqr0: 5.42256658,
                q99_abs_dev: 6.80536480,
            }),
            mix_centers: Some(mix_centers),
            mix_weights: Some(mix_weights),
            target: mix_t,
        },
        BenchCase {
            name: "Uncapped sym 2-mode 4D t_3",
            category: TargetCategory::MultimodalStudentT,
            expect_imh: true,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: Some(0),
            ref_stats: None,
            mix_centers: Some(sym_centers),
            mix_weights: Some(sym_weights),
            target: sym_t,
        },
        BenchCase {
            name: "4D het-nu 2-mode (t_5 s=1, t_1.5 s=2.5)",
            category: TargetCategory::MultimodalStudentT,
            expect_imh: true,
            arm_a_kernel: CascadeKernel::MultiChartBridge,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: Some(het_centers),
            mix_weights: Some(het_weights),
            target: het_t,
        },
        // 3. Tail traps (must NOT route to FrozenStudentImh)
        BenchCase {
            name: "4D corr k=100 + 1500-nat lapse trap",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: correlated_k100_high_lapse_trap_4d(),
        },
        BenchCase {
            name: "Product-t_3 10D (trap)",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: Some(RefStats {
                med0: 0.0,
                iqr0: 1.52978466,
                q99_abs_dev: 5.84090931,
            }),
            mix_centers: None,
            mix_weights: None,
            target: product_t_10d(3.0),
        },
        BenchCase {
            name: "Rot Product-t_3 10D (trap)",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: rotated_product_t_10d(3.0),
        },
        BenchCase {
            name: "2D Product-t_1 rot 45 (trap)",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: rotated_product_t_2d_45(1.0),
        },
        BenchCase {
            name: "2D Product-t_1.5 rot 45 (trap)",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: rotated_product_t_2d_45(1.5),
        },
        BenchCase {
            name: "4D Product-t_2 Hadamard (trap)",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: hadamard_product_t_4d(2.0),
        },
        BenchCase {
            name: "10D mixed (x1~t_1.5, 9D t_5)",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: mixed_partial_heavy_tail(10, 1.5, 5.0),
        },
        BenchCase {
            name: "20D mixed (x1~t_2, 19D t_8)",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: mixed_partial_heavy_tail(20, 2.0, 8.0),
        },
        BenchCase {
            name: "4D t_0.3 (ultra-heavy trap)",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: iso_student_t(4, 0.3),
        },
        BenchCase {
            name: "Hyperbolic 10D (trap)",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: hyperbolic_10d(),
        },
        BenchCase {
            name: "Stretched-Exp 10D (trap)",
            category: TargetCategory::TailTrap,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: stretched_exp_10d(),
        },
        // 4. Curved & High-d regressions (must NOT route to FrozenStudentImh)
        BenchCase {
            name: "4D Banana",
            category: TargetCategory::Regression,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: banana_4d(),
        },
        BenchCase {
            name: "10D Neal's Funnel",
            category: TargetCategory::Regression,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::AdaptiveWalnuts,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: neals_funnel_10d(),
        },
        BenchCase {
            name: "10D Gaussian",
            category: TargetCategory::Regression,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::RowMhmc,
            max_evals_override: None,
            ref_stats: Some(RefStats {
                med0: 0.0,
                iqr0: 1.34897950,
                q99_abs_dev: 2.57582930,
            }),
            mix_centers: None,
            mix_weights: None,
            target: diag_gaussian(vec![1.0; 10]),
        },
        BenchCase {
            name: "100D Ill-Cond Gaussian",
            category: TargetCategory::Regression,
            expect_imh: false,
            arm_a_kernel: CascadeKernel::RowMhmc,
            max_evals_override: None,
            ref_stats: None,
            mix_centers: None,
            mix_weights: None,
            target: diag_gaussian(scales_100),
        },
    ]
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = ((sorted.len() - 1) as f64 * p).clamp(0.0, (sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(f64::total_cmp);
    quantile(vals, 0.5)
}

fn parse_prod_imh_acc(notes: &[String]) -> Option<f64> {
    for n in notes {
        if let Some(pos) = n.find("prod_imh_acc=") {
            let rest = &n[pos + "prod_imh_acc=".len()..];
            let token = rest.split(|c: char| c == ',' || c.is_whitespace()).next()?;
            if let Ok(v) = token.parse::<f64>() {
                return Some(v);
            }
        }
    }
    None
}

fn kernel_short(k: Option<CascadeKernel>) -> &'static str {
    match k {
        Some(CascadeKernel::AdaptiveWalnuts) => "AdaptiveWalnuts",
        Some(CascadeKernel::RowMhmc) => "RowMhmc",
        Some(CascadeKernel::MultiChartBridge) => "MultiChartBridge",
        Some(CascadeKernel::FrozenStudentImh) => "FrozenStudentImh",
        Some(CascadeKernel::SqueezeRejection1D) => "SqueezeRejection1D",
        Some(CascadeKernel::EssAsis) => "EssAsis",
        Some(CascadeKernel::LockstepW4Mams) => "LockstepW4Mams",
        None => "None",
    }
}

struct ArcTarget(Arc<dyn Target + Send + Sync>);
impl Target for ArcTarget {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        self.0.log_density(x)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.0.log_density_grad(x, grad)
    }
}

#[test]
fn heavy_tail_routing_and_trap_regression() {
    let suite = build_suite();
    for case in &suite {
        let tgt = ArcTarget(Arc::clone(&case.target));
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 200,
            max_evals: case.max_evals_override.unwrap_or(50_000),
            seed: 0,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&tgt, &cfg);
        assert!(
            !out.abstained,
            "{}: unexpectedly abstained: {:?}",
            case.name, out.abstain_reason
        );
        if case.expect_imh {
            assert_eq!(
                out.diagnostics.kernel,
                Some(CascadeKernel::FrozenStudentImh),
                "{}: expected FrozenStudentImh, got {:?}, notes={:?}",
                case.name,
                out.diagnostics.kernel,
                out.diagnostics.notes
            );
        } else {
            assert_ne!(
                out.diagnostics.kernel,
                Some(CascadeKernel::FrozenStudentImh),
                "{}: MUST NOT route to FrozenStudentImh, notes={:?}",
                case.name,
                out.diagnostics.notes
            );
        }
    }
}

#[test]
#[ignore = "full 8-seed paired ablation benchmark (run with --release -- --ignored --nocapture)"]
fn heavy_tail_paired_ablation_8_seeds() {
    let suite = build_suite();
    let seeds: Vec<u64> = (0..8).collect();
    let mut failed_cases: Vec<&'static str> = Vec::new();

    println!(
        "| Target | Arm A Route | Arm A Med Evals | Arm F Route | Arm F Med Evals | Speedup | Arm F IMH Acc | Arm F Med IQR Err | Arm F 99% Tail (exact=0.01) | Arm F Mode L1 | Gate |"
    );
    println!("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|");

    for case in &suite {
        let tgt = ArcTarget(Arc::clone(&case.target));
        let max_evals = case.max_evals_override.unwrap_or(200_000);
        let mut a_evals = Vec::with_capacity(seeds.len());
        let mut f_evals = Vec::with_capacity(seeds.len());
        let mut f_imh_accs = Vec::new();
        let mut f_iqr_errs = Vec::new();
        let mut f_tail_excs = Vec::new();
        let mut f_mode_l1s = Vec::new();
        let mut a_route_label = "None";
        let mut f_imh_count = 0_usize;
        let mut f_last_route = "None";
        let mut f_abstain_count = 0_usize;

        for &seed in &seeds {
            let cfg_a = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 1000,
                max_evals,
                seed,
                force_kernel: Some(case.arm_a_kernel),
                ..CascadeConfig::default()
            };
            let out_a = run_cascade(&tgt, &cfg_a);
            a_route_label = kernel_short(out_a.diagnostics.kernel);
            a_evals.push(out_a.diagnostics.total_evals as f64);

            let cfg_f = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 1000,
                max_evals,
                seed,
                force_kernel: None,
                ..CascadeConfig::default()
            };
            let out_f = run_cascade(&tgt, &cfg_f);
            if out_f.abstained {
                f_abstain_count += 1;
            }
            if out_f.diagnostics.kernel == Some(CascadeKernel::FrozenStudentImh) {
                f_imh_count += 1;
            }
            f_last_route = kernel_short(out_f.diagnostics.kernel);
            f_evals.push(out_f.diagnostics.total_evals as f64);
            if let Some(acc) = parse_prod_imh_acc(&out_f.diagnostics.notes) {
                f_imh_accs.push(acc);
            }

            let draws: Vec<&Vec<f64>> = out_f.chains.iter().flatten().collect();
            if !draws.is_empty() {
                if let Some(rs) = case.ref_stats {
                    let mut x0: Vec<f64> = draws.iter().map(|v| v[0]).collect();
                    x0.sort_by(f64::total_cmp);
                    let iqr0 = quantile(&x0, 0.75) - quantile(&x0, 0.25);
                    f_iqr_errs.push((iqr0 - rs.iqr0).abs());
                    let exc = draws
                        .iter()
                        .filter(|v| (v[0] - rs.med0).abs() > rs.q99_abs_dev)
                        .count() as f64
                        / draws.len() as f64;
                    f_tail_excs.push(exc);
                }
                if let (Some(centers), Some(weights)) = (&case.mix_centers, &case.mix_weights) {
                    let mut counts = vec![0_usize; centers.len()];
                    for v in &draws {
                        let best = centers
                            .iter()
                            .enumerate()
                            .min_by(|(_, a), (_, b)| {
                                let da: f64 = v.iter().zip(*a).map(|(x, c)| (x - c).powi(2)).sum();
                                let db: f64 = v.iter().zip(*b).map(|(x, c)| (x - c).powi(2)).sum();
                                da.total_cmp(&db)
                            })
                            .unwrap()
                            .0;
                        counts[best] += 1;
                    }
                    let tot = draws.len() as f64;
                    let l1: f64 = counts
                        .iter()
                        .zip(weights)
                        .map(|(&c, &w)| (c as f64 / tot - w).abs())
                        .sum();
                    f_mode_l1s.push(l1);
                }
            }
        }

        let med_a = median_f64(&mut a_evals);
        let med_f = median_f64(&mut f_evals);
        let speedup = if med_f > 0.0 { med_a / med_f } else { 0.0 };
        let f_route_str = if f_imh_count == seeds.len() {
            "FrozenStudentImh (8/8)".to_string()
        } else if f_imh_count == 0 {
            format!("{f_last_route} (0/8 IMH)")
        } else {
            format!("Mixed ({f_imh_count}/8 IMH)")
        };
        let imh_acc_str = if f_imh_accs.is_empty() {
            "n/a".to_string()
        } else {
            format!("{:.3}", median_f64(&mut f_imh_accs))
        };
        let iqr_str = if f_iqr_errs.is_empty() {
            "n/a".to_string()
        } else {
            format!("{:.3}", median_f64(&mut f_iqr_errs))
        };
        let tail_str = if f_tail_excs.is_empty() {
            "n/a".to_string()
        } else {
            format!("{:.4}", median_f64(&mut f_tail_excs))
        };
        let mode_str = if f_mode_l1s.is_empty() {
            "n/a".to_string()
        } else {
            format!("{:.3}", median_f64(&mut f_mode_l1s))
        };

        let iqr_ok = if f_iqr_errs.is_empty() {
            true
        } else {
            let med_iqr = median_f64(&mut f_iqr_errs.clone());
            let tol = match case.category {
                TargetCategory::MultimodalStudentT => 0.50,
                _ => 0.15,
            };
            med_iqr <= tol
        };
        let tail_ok = if f_tail_excs.is_empty() {
            true
        } else {
            let med_tail = median_f64(&mut f_tail_excs.clone());
            (0.004..=0.020).contains(&med_tail)
        };

        let pass = match case.category {
            TargetCategory::EllipticalStudentT if case.expect_imh => {
                f_abstain_count == 0
                    && f_imh_count == seeds.len()
                    && med_f < 15_000.0
                    && !f_imh_accs.is_empty()
                    && median_f64(&mut f_imh_accs.clone()) >= 0.70
                    && iqr_ok
                    && tail_ok
            }
            TargetCategory::MultimodalStudentT => {
                f_abstain_count == 0
                    && f_imh_count == seeds.len()
                    && !f_mode_l1s.is_empty()
                    && median_f64(&mut f_mode_l1s.clone()) <= 0.15
                    && iqr_ok
                    && tail_ok
            }
            TargetCategory::EllipticalStudentT
            | TargetCategory::TailTrap
            | TargetCategory::Regression => {
                f_abstain_count == 0 && f_imh_count == 0 && iqr_ok && tail_ok
            }
        };
        if !pass {
            failed_cases.push(case.name);
        }
        let gate_str = if pass { "PASS" } else { "FAIL" };

        println!(
            "| {} | {} | {:.0} | {} | {:.0} | {:.2}x | {} | {} | {} | {} | {} |",
            case.name,
            a_route_label,
            med_a,
            f_route_str,
            med_f,
            speedup,
            imh_acc_str,
            iqr_str,
            tail_str,
            mode_str,
            gate_str
        );
    }

    assert!(
        failed_cases.is_empty(),
        "ablation gates failed for: {failed_cases:?}"
    );
}

#[test]
fn capped_imh_rejection_does_not_abstain() {
    let tgt = ArcTarget(contaminated_t3_10d());
    for max_evals in [6_000_usize, 10_000_usize] {
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 200,
            max_evals,
            seed: 0,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&tgt, &cfg);
        assert!(
            !out.abstained,
            "max_evals={max_evals}: unexpectedly abstained: {:?}",
            out.abstain_reason
        );
        assert_ne!(
            out.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "max_evals={max_evals}: contaminated 10D t_3 + 1% scale-100 MUST reject IMH, notes={:?}",
            out.diagnostics.notes
        );
        assert!(
            !out.chains.is_empty() && out.chains.iter().all(|ch| !ch.is_empty()),
            "max_evals={max_evals}: expected non-empty fallback chains"
        );
        assert!(
            out.chains.iter().flatten().flatten().all(|v| v.is_finite()),
            "max_evals={max_evals}: fallback produced non-finite draws"
        );
    }
}

#[test]
fn short_4x5_student_t_routes_to_imh() {
    let tgt = ArcTarget(iso_student_t(10, 3.0));
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 5,
        max_evals: 50_000,
        seed: 0,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&tgt, &cfg);
    assert!(
        !out.abstained,
        "short 4x5 10D t_3 unexpectedly abstained: {:?}",
        out.abstain_reason
    );
    assert_eq!(
        out.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh),
        "short 4x5 10D t_3 must route to FrozenStudentImh, got {:?}, notes={:?}",
        out.diagnostics.kernel,
        out.diagnostics.notes
    );
    assert_eq!(out.chains.len(), 4);
    assert!(out.chains.iter().all(|ch| ch.len() == 5));
    assert!(
        out.chains.iter().flatten().flatten().all(|v| v.is_finite()),
        "short 4x5 10D t_3 produced non-finite draws"
    );
}

#[test]
fn uncapped_isotropic_50d_symmetry_evals_bounded() {
    let tgt = ArcTarget(hyperbolic_nd(50));
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 50,
        max_evals: 0,
        seed: 0,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&tgt, &cfg);
    assert!(
        !out.abstained,
        "uncapped isotropic 50D hyperbolic abstained: {:?}",
        out.abstain_reason
    );
    assert_ne!(
        out.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh),
        "uncapped isotropic 50D hyperbolic must not route to FrozenStudentImh, notes={:?}",
        out.diagnostics.notes
    );
    assert!(
        out.diagnostics.symmetry_evals < 5_000,
        "uncapped isotropic 50D hyperbolic symmetry_evals={} (expected < 5000)",
        out.diagnostics.symmetry_evals
    );
}

#[test]
fn heterogeneous_nu_scale_2mode_t_routes_and_recovers_tails() {
    let (target, centers, weights) = heterogeneous_2mode_t_4d();
    let tgt = ArcTarget(target);
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 1000,
        max_evals: 100_000,
        seed: 0,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&tgt, &cfg);
    assert!(
        !out.abstained,
        "heterogeneous 2-mode t mixture abstained: {:?}",
        out.abstain_reason
    );
    assert_eq!(
        out.diagnostics.kernel,
        Some(CascadeKernel::FrozenStudentImh),
        "expected FrozenStudentImh on heterogeneous 2-mode t mixture, got {:?}, notes={:?}",
        out.diagnostics.kernel,
        out.diagnostics.notes
    );
    let draws: Vec<&Vec<f64>> = out.chains.iter().flatten().collect();
    assert_eq!(draws.len(), 4000);
    assert!(draws.iter().all(|v| v.iter().all(|x| x.is_finite())));

    // Check mode recovery (L1 <= 0.10 against exact [0.5, 0.5] weights).
    let mut counts = [0_usize; 2];
    for v in &draws {
        let d0: f64 = v
            .iter()
            .zip(&centers[0])
            .map(|(x, c)| (x - c).powi(2))
            .sum();
        let d1: f64 = v
            .iter()
            .zip(&centers[1])
            .map(|(x, c)| (x - c).powi(2))
            .sum();
        counts[usize::from(d1 < d0)] += 1;
    }
    let tot = draws.len() as f64;
    let mode_l1: f64 = counts
        .iter()
        .zip(&weights)
        .map(|(&c, &w)| (c as f64 / tot - w).abs())
        .sum();
    assert!(
        mode_l1 <= 0.10,
        "heterogeneous 2-mode t mixture mode L1={mode_l1:.3} (counts={counts:?})"
    );

    // Check heavy t_1.5 tail preservation on coordinate 1 (exact marginal: 0.5 * t_5(0, 1) +
    // 0.5 * t_1.5(0, 2.5)). For t_1.5(0, 2.5), P(|x1| > 2.5 * 17.8203) = 0.01, so the mixture
    // has P(|x1| > 2.5 * 5.8) ~ 0.025 and P(|x1| > 2.5 * 17.82) ~ 0.005.
    let exc_far = draws
        .iter()
        .filter(|v| v[1].abs() > 2.5 * 17.82031051)
        .count() as f64
        / tot;
    assert!(
        (0.001..=0.015).contains(&exc_far),
        "heterogeneous 2-mode t_1.5 far-tail exceedance={exc_far:.4} (expected ~0.005)"
    );
}

#[test]
fn correlated_k100_high_lapse_trap_rejects_imh_and_prunes_trap() {
    let tgt = ArcTarget(correlated_k100_high_lapse_trap_4d());
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 400,
        max_evals: 120_000,
        seed: 0,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&tgt, &cfg);
    assert!(
        !out.abstained,
        "correlated k=100 + high-lapse trap abstained: {:?}",
        out.abstain_reason
    );
    assert_eq!(
        out.diagnostics.kernel,
        Some(CascadeKernel::AdaptiveWalnuts),
        "expected AdaptiveWalnuts (must NOT admit FrozenStudentImh), got {:?}, notes={:?}",
        out.diagnostics.kernel,
        out.diagnostics.notes
    );
    let draws: Vec<&Vec<f64>> = out.chains.iter().flatten().collect();
    assert_ne!(draws.len(), 0, "expected non-empty draws");
    assert!(draws.iter().all(|v| v.iter().all(|x| x.is_finite())));

    // All posterior mass is in the main mode around 0; none should be stuck in the lapse trap
    // at [3, -3, -3, 3].
    let mut mean = [0.0_f64; 4];
    for v in &draws {
        for j in 0..4 {
            mean[j] += v[j];
        }
    }
    for m in &mut mean {
        *m /= draws.len() as f64;
    }
    let mean_err = mean.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        mean_err < 0.25,
        "posterior mean drifted from origin (possible lapse-trap contamination): mean={mean:?}"
    );
    let trap_hits = draws
        .iter()
        .filter(|v| {
            let d_main: f64 = v.iter().map(|x| x * x).sum();
            let d_trap: f64 = v
                .iter()
                .zip(&[3.0, -3.0, -3.0, 3.0])
                .map(|(x, c)| (x - c).powi(2))
                .sum();
            d_trap < d_main
        })
        .count();
    assert_eq!(
        trap_hits, 0,
        "expected 0 draws in 1500-nat lapse trap, got {trap_hits}"
    );
}
