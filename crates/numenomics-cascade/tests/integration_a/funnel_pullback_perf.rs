//! Win #3 (10x Win Hunt) benchmarks and adversarial/bad-condition regression tests for:
//! - `SubspaceFunnel::fit_with_deadline`
//! - `CondGaussianTransport` (`forward_into`, `pullback_grad_into`)
//! - `MultiDriverCgtt` & `CgttTarget` (`forward`, `pullback_grad`, `log_density_grad`)
//! - End-to-end `run_cascade_v06` on rotated funnel, rotated hierarchy, and `sas_ar1`.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use core::hint::black_box;
use std::time::Instant;

use numenomics_cascade::cascade::v06::cond_gaussian::CondGaussianTransport;
use numenomics_cascade::cascade::v06::subspace_funnel::SubspaceFunnel;
use numenomics_cascade::cascade::v06::{V06RunConfig, run_cascade_v06};
use numenomics_cascade::cascade::{CgttChild, CgttTarget, MultiDriverCgtt};
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_core::rng::{PhaseDomain, Substream};

type Chain = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// Test sizes scale with the build profile (matching `tests/common/mod.rs`) so debug CI stays
/// fast while release runs full high-dimensional checks.
const RELEASE: bool = !cfg!(debug_assertions);

fn normals(rng: &mut Substream, n: usize) -> Vec<f64> {
    (0..n).map(|_| rng.normal_f64()).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    numenomics_core::simd::dot(a, b)
}

/// Random orthogonal `d x d` matrix (row-major, columns orthonormal).
fn random_orth(rng: &mut Substream, d: usize) -> Vec<f64> {
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    while cols.len() < d {
        let mut v = normals(rng, d);
        for _ in 0..2 {
            for b in &cols {
                let c = dot(&v, b);
                for (vi, &bi) in v.iter_mut().zip(b) {
                    *vi -= c * bi;
                }
            }
        }
        let nrm = dot(&v, &v).sqrt();
        if nrm > 1e-6 {
            for vi in &mut v {
                *vi /= nrm;
            }
            cols.push(v);
        }
    }
    let mut m = vec![0.0_f64; d * d];
    for (j, col) in cols.iter().enumerate() {
        for (i, &val) in col.iter().enumerate() {
            m[i * d + j] = val;
        }
    }
    m
}

/// Rotated Neal funnel target (`v ~ N(0, 3^2)`, `x_j | v ~ N(0, exp(v/2)^2)`), rotated by `Q`.
struct RotatedFunnelTarget {
    d: usize,
    q: Vec<f64>,
    qt: Vec<f64>,
}

impl RotatedFunnelTarget {
    fn new(d: usize, seed: u64) -> Self {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, d as u32, 0);
        let q = random_orth(&mut rng, d);
        let mut qt = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                qt[j * d + i] = q[i * d + j];
            }
        }
        Self { d, q, qt }
    }

    fn sample_chains(&self, n_chains: usize, n_per_chain: usize, seed: u64) -> Vec<Chain> {
        let d = self.d;
        let r = d - 1;
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 1, d as u64);
        (0..n_chains)
            .map(|_| {
                let mut xs = Vec::with_capacity(n_per_chain);
                let mut gs = Vec::with_capacity(n_per_chain);
                for _ in 0..n_per_chain {
                    let t = 3.0 * rng.normal_f64();
                    let s = (0.5 * t).exp();
                    let mut x = vec![0.0_f64; d];
                    let mut g = vec![0.0_f64; d];
                    x[0] = t;
                    let mut g0 = -t / 9.0 - 0.5 * r as f64;
                    for j in 1..d {
                        let e = rng.normal_f64();
                        x[j] = e * s;
                        g[j] = -e / s;
                        g0 += 0.5 * e * e;
                    }
                    g[0] = g0;
                    let mut z = vec![0.0_f64; d];
                    let mut gz = vec![0.0_f64; d];
                    numenomics_core::simd::gemv_row_major(&self.q, d, d, &x, &mut z);
                    numenomics_core::simd::gemv_row_major(&self.q, d, d, &g, &mut gz);
                    xs.push(z);
                    gs.push(gz);
                }
                (xs, gs)
            })
            .collect()
    }
}

impl Target for RotatedFunnelTarget {
    fn dim(&self) -> usize {
        self.d
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        let mut g = vec![0.0_f64; self.d];
        self.log_density_grad(z, &mut g)
    }

    fn log_density_grad(&self, z: &[f64], gz: &mut [f64]) -> f64 {
        let d = self.d;
        let mut x = vec![0.0_f64; d];
        numenomics_core::simd::gemv_row_major(&self.qt, d, d, z, &mut x);
        let t = x[0];
        if t.abs() > 100.0 {
            gz.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let inv_s2 = (-t).exp();
        let mut lp = -0.5 * t * t / 9.0 - 0.5 * (d - 1) as f64 * t;
        let mut gx = vec![0.0_f64; d];
        let mut g0 = -t / 9.0 - 0.5 * (d - 1) as f64;
        for j in 1..d {
            let xj = x[j];
            let q = xj * xj * inv_s2;
            lp -= 0.5 * q;
            gx[j] = -xj * inv_s2;
            g0 += 0.5 * q;
        }
        gx[0] = g0;
        numenomics_core::simd::gemv_row_major(&self.q, d, d, &gx, gz);
        lp
    }
}

/// Rotated centered hierarchical model (`mu`, `log_tau`, `theta_1..theta_{d-2}`), rotated by `Q`.
struct RotatedHierarchyTarget {
    d: usize,
    q: Vec<f64>,
    qt: Vec<f64>,
    y: Vec<f64>,
    inv_sig2: Vec<f64>,
}

impl RotatedHierarchyTarget {
    fn new(d: usize, seed: u64) -> Self {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 2, d as u64);
        let q = random_orth(&mut rng, d);
        let mut qt = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                qt[j * d + i] = q[i * d + j];
            }
        }
        let j_n = d - 2;
        let y: Vec<f64> = (0..j_n).map(|_| 5.0 + 4.0 * rng.normal_f64()).collect();
        let inv_sig2: Vec<f64> = (0..j_n)
            .map(|i| {
                let s = 8.0 + (i % 7) as f64 * 1.5;
                1.0 / (s * s)
            })
            .collect();
        Self {
            d,
            q,
            qt,
            y,
            inv_sig2,
        }
    }

    fn eval_base(&self, x: &[f64], gx: &mut [f64]) -> f64 {
        let j_n = self.d - 2;
        let mu = x[0];
        let log_tau = x[1];
        if log_tau.abs() > 80.0 {
            gx.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let inv_tau2 = (-2.0 * log_tau).exp();
        let tau2_over_25 = (2.0 * log_tau).exp() / 25.0;
        let mut lp = -0.5 * (mu / 5.0).powi(2) + log_tau - (1.0 + tau2_over_25).ln();
        let mut g0 = -mu / 25.0;
        let mut g1 = 1.0 - 2.0 * tau2_over_25 / (1.0 + tau2_over_25);
        for j in 0..j_n {
            let th = x[2 + j];
            let diff = th - mu;
            let obs = th - self.y[j];
            let w = self.inv_sig2[j];
            lp += -0.5 * inv_tau2 * diff * diff - log_tau - 0.5 * w * obs * obs;
            gx[2 + j] = -inv_tau2 * diff - w * obs;
            g0 += inv_tau2 * diff;
            g1 += inv_tau2 * diff * diff - 1.0;
        }
        gx[0] = g0;
        gx[1] = g1;
        lp
    }

    fn mouth_warmup(&self, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 3, self.d as u64);
        let j_n = self.d - 2;
        (0..n)
            .map(|_| {
                let mu = 5.0 + 3.0 * rng.normal_f64();
                let log_tau = 0.5 + 2.5 * rng.uniform_f64();
                let tau = log_tau.exp();
                let mut x = vec![0.0_f64; self.d];
                x[0] = mu;
                x[1] = log_tau;
                for j in 0..j_n {
                    x[2 + j] = mu + tau * rng.normal_f64();
                }
                let mut z = vec![0.0_f64; self.d];
                numenomics_core::simd::gemv_row_major(&self.q, self.d, self.d, &x, &mut z);
                z
            })
            .collect()
    }

    fn sample_chains(&self, n_chains: usize, n_per_chain: usize, seed: u64) -> Vec<Chain> {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 4, self.d as u64);
        let j_n = self.d - 2;
        (0..n_chains)
            .map(|_| {
                let mut xs = Vec::with_capacity(n_per_chain);
                let mut gs = Vec::with_capacity(n_per_chain);
                for _ in 0..n_per_chain {
                    let mu = 5.0 + 3.0 * rng.normal_f64();
                    let log_tau = -1.0 + 3.5 * rng.uniform_f64();
                    let tau = log_tau.exp();
                    let mut x = vec![0.0_f64; self.d];
                    x[0] = mu;
                    x[1] = log_tau;
                    for j in 0..j_n {
                        x[2 + j] = mu + tau * rng.normal_f64();
                    }
                    let mut z = vec![0.0_f64; self.d];
                    let mut gz = vec![0.0_f64; self.d];
                    numenomics_core::simd::gemv_row_major(&self.q, self.d, self.d, &x, &mut z);
                    self.log_density_grad(&z, &mut gz);
                    xs.push(z);
                    gs.push(gz);
                }
                (xs, gs)
            })
            .collect()
    }
}

impl Target for RotatedHierarchyTarget {
    fn dim(&self) -> usize {
        self.d
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        let mut g = vec![0.0_f64; self.d];
        self.log_density_grad(z, &mut g)
    }

    fn log_density_grad(&self, z: &[f64], gz: &mut [f64]) -> f64 {
        let d = self.d;
        let mut x = vec![0.0_f64; d];
        let mut gx = vec![0.0_f64; d];
        numenomics_core::simd::gemv_row_major(&self.qt, d, d, z, &mut x);
        let lp = self.eval_base(&x, &mut gx);
        numenomics_core::simd::gemv_row_major(&self.q, d, d, &gx, gz);
        lp
    }
}

/// Non-Gaussian correlated Sinh-Arcsinh AR(1) target (matching `v06_profile_bench`).
struct SasAr1Target {
    dim: usize,
    eps: f64,
    tau: f64,
    rho: f64,
}

impl SasAr1Target {
    fn new(dim: usize) -> Self {
        Self {
            dim,
            eps: 0.3,
            tau: 0.7,
            rho: 0.5,
        }
    }
}

impl Target for SasAr1Target {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, theta: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim];
        self.log_density_grad(theta, &mut g)
    }

    fn log_density_grad(&self, theta: &[f64], grad: &mut [f64]) -> f64 {
        let d = self.dim;
        let r = self.rho;
        let inv_1m_r2 = 1.0 / (1.0 - r * r);
        let ln_tau = self.tau.ln();
        let mut y = vec![0.0_f64; d];
        let mut ch = vec![0.0_f64; d];
        let mut th = vec![0.0_f64; d];
        let mut log_jac = 0.0_f64;
        for i in 0..d {
            let x = theta[i];
            let u = self.tau * x.asinh() - self.eps;
            if u.abs() > 300.0 {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let a = u.abs();
            let lc = a + (-2.0 * a).exp().ln_1p() - core::f64::consts::LN_2;
            y[i] = u.sinh();
            ch[i] = u.cosh();
            th[i] = u.tanh();
            log_jac += ln_tau + lc - 0.5 * (1.0 + x * x).ln();
        }
        let mut quad = 0.0_f64;
        for i in 0..d {
            let yi = y[i];
            let diag = if i == 0 || i == d - 1 {
                1.0
            } else {
                1.0 + r * r
            };
            let mut acc = diag * yi;
            if i > 0 {
                acc -= r * y[i - 1];
            }
            if i + 1 < d {
                acc -= r * y[i + 1];
            }
            let py_i = acc * inv_1m_r2;
            quad += yi * py_i;
            let x = theta[i];
            let one_p_x2 = 1.0 + x * x;
            let inv_sqrt = one_p_x2.sqrt().recip();
            grad[i] = (-py_i * ch[i] + th[i]) * self.tau * inv_sqrt - x / one_p_x2;
        }
        -0.5 * quad + log_jac
    }
}

fn sample_student_t_chains(
    d: usize,
    nu: usize,
    n_chains: usize,
    n_per_chain: usize,
    seed: u64,
) -> Vec<Chain> {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 5, d as u64);
    let q = random_orth(&mut rng, d);
    (0..n_chains)
        .map(|_| {
            let mut xs = Vec::with_capacity(n_per_chain);
            let mut gs = Vec::with_capacity(n_per_chain);
            for _ in 0..n_per_chain {
                let chi: f64 = normals(&mut rng, nu).iter().map(|e| e * e).sum();
                let scale = (nu as f64 / chi).sqrt();
                let x: Vec<f64> = normals(&mut rng, d).iter().map(|e| e * scale).collect();
                let k = (nu as f64 + d as f64) / (nu as f64 + dot(&x, &x));
                let g: Vec<f64> = x.iter().map(|v| -k * v).collect();
                let mut z = vec![0.0_f64; d];
                let mut gz = vec![0.0_f64; d];
                numenomics_core::simd::gemv_row_major(&q, d, d, &x, &mut z);
                numenomics_core::simd::gemv_row_major(&q, d, d, &g, &mut gz);
                xs.push(z);
                gs.push(gz);
            }
            (xs, gs)
        })
        .collect()
}

fn build_cgtt(d: usize, r: usize, seed: u64) -> MultiDriverCgtt {
    let m = d - r;
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 6, d as u64);
    let w = random_orth(&mut rng, d);
    let mut w_a = vec![0.0; d * r];
    let mut w_b = vec![0.0; d * m];
    for i in 0..d {
        for k in 0..r {
            w_a[i * r + k] = w[i * d + k];
        }
        for j in 0..m {
            w_b[i * m + j] = w[i * d + r + j];
        }
    }
    let q = random_orth(&mut rng, m);
    let children = (0..m)
        .map(|_| CgttChild {
            alpha: rng.normal_f64(),
            beta: (0..r).map(|_| 0.8 * rng.normal_f64()).collect(),
            gamma: rng.normal_f64() - 1.0,
            delta: (0..r).map(|_| 0.8 * rng.normal_f64()).collect(),
            c: 1.5 * rng.normal_f64(),
            m0: rng.normal_f64(),
        })
        .collect();
    MultiDriverCgtt::new(d, r, w_a, w_b, q, children).expect("valid CGTT")
}

fn bench_us(min_iters: usize, target_ms: f64, mut f: impl FnMut()) -> f64 {
    for _ in 0..min_iters.clamp(2, 32) {
        f();
    }
    let mut iters = min_iters;
    loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        if elapsed_ns >= target_ms * 1e6 || iters >= 2_000_000 {
            return (elapsed_ns / (iters as f64)) * 1e-3;
        }
        let scale = ((target_ms * 1e6) / elapsed_ns.max(1.0)).clamp(2.0, 16.0);
        iters = ((iters as f64) * scale) as usize;
    }
}

#[test]
#[ignore = "Release micro + E2E benchmark for Win #3 (10WH)"]
fn bench_win3_all() {
    println!("\n=== 1. SubspaceFunnel::fit_with_deadline ===");
    for &d in &[50_usize, 100, 200] {
        let tgt = RotatedFunnelTarget::new(d, 100 + d as u64);
        let n_per = (4 * d).max(160);
        let chains = tgt.sample_chains(4, n_per, 200 + d as u64);
        let views: Vec<_> = chains
            .iter()
            .map(|(p, g)| (p.as_slice(), g.as_slice()))
            .collect();
        let t0 = Instant::now();
        let found = SubspaceFunnel::fit_with_deadline(&views, None);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "RotatedFunnel D={d:>3} (n={}): {:>8.2} ms | blocks={} children={:?}",
            4 * n_per,
            ms,
            found.len(),
            found
                .iter()
                .map(SubspaceFunnel::n_children)
                .collect::<Vec<_>>()
        );
    }

    for &d in &[100_usize, 200] {
        let n_per = (4 * d).max(160);
        let chains = sample_student_t_chains(d, 5, 4, n_per, 300 + d as u64);
        let views: Vec<_> = chains
            .iter()
            .map(|(p, g)| (p.as_slice(), g.as_slice()))
            .collect();
        let t0 = Instant::now();
        let found = SubspaceFunnel::fit_with_deadline(&views, None);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "StudentT(5)   D={d:>3} (n={}): {:>8.2} ms | blocks={} (expect 0)",
            4 * n_per,
            ms,
            found.len()
        );
    }

    {
        let d = 60;
        let tgt = RotatedHierarchyTarget::new(d, 400);
        let chains = tgt.sample_chains(4, 240, 401);
        let views: Vec<_> = chains
            .iter()
            .map(|(p, g)| (p.as_slice(), g.as_slice()))
            .collect();
        let t0 = Instant::now();
        let found = SubspaceFunnel::fit_with_deadline(&views, None);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "RotatedHier   D={d:>3} (n=960): {:>8.2} ms | blocks={}",
            ms,
            found.len()
        );
    }

    {
        // 16 chains x 240 draws = 3840 draws stress test
        let d = 60;
        let tgt = RotatedFunnelTarget::new(d, 450);
        let chains = tgt.sample_chains(16, 240, 451);
        let views: Vec<_> = chains
            .iter()
            .map(|(p, g)| (p.as_slice(), g.as_slice()))
            .collect();
        let t0 = Instant::now();
        let found = SubspaceFunnel::fit_with_deadline(&views, None);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "MultiChain16  D={d:>3} (n=3840): {:>8.2} ms | blocks={} children={:?}",
            ms,
            found.len(),
            found
                .iter()
                .map(SubspaceFunnel::n_children)
                .collect::<Vec<_>>()
        );
    }

    println!("\n=== 2. CondGaussianTransport forward_into + pullback_grad_into ===");
    for &d in &[50_usize, 100, 200] {
        let tgt = RotatedHierarchyTarget::new(d, 500 + d as u64);
        let warmup = tgt.mouth_warmup(80, 600 + d as u64);
        let (opt, diag) = CondGaussianTransport::discover_and_fit(&warmup, &mut |z| {
            let mut g = vec![0.0; d];
            let lp = tgt.log_density_grad(z, &mut g);
            Some((lp, g))
        });
        let transport = opt.unwrap_or_else(|| panic!("CondGaussian D={d} failed: {diag:?}"));
        let mut rng = Substream::new(700 + d as u64, PhaseDomain::Pilot, 0, 0);
        let u = normals(&mut rng, d);
        let gx = normals(&mut rng, d);
        let mut x = vec![0.0_f64; d];
        let mut gu = vec![0.0_f64; d];
        let us = bench_us(100, 60.0, || {
            let ld = transport.forward_into(black_box(&u), black_box(&mut x));
            transport.pullback_grad_into(black_box(&u), black_box(&gx), black_box(&mut gu));
            black_box((ld, gu[0]));
        });
        println!("CondGaussian  D={d:>3}: {us:>8.3} us/eval");
    }

    println!("\n=== 3. MultiDriverCgtt forward + pullback_grad & CgttTarget ===");
    for &d in &[50_usize, 100, 200] {
        let r = 2;
        let map = build_cgtt(d, r, 800 + d as u64);
        let mut rng = Substream::new(900 + d as u64, PhaseDomain::Pilot, 0, 0);
        let x: Vec<f64> = normals(&mut rng, d).into_iter().map(|v| 0.3 * v).collect();
        let gz = normals(&mut rng, d);
        let us_pair = bench_us(100, 60.0, || {
            let (z, ld) = map.forward_latent(black_box(&x));
            let gu = map.pullback_grad_latent(black_box(&x), black_box(&gz));
            black_box((z[0], ld, gu[0]));
        });
        let base = FnTarget::new(
            d,
            |z: &[f64]| -0.5 * dot(z, z),
            |z: &[f64], g: &mut [f64]| {
                for i in 0..z.len() {
                    g[i] = -z[i];
                }
                -0.5 * dot(z, z)
            },
        );
        let pulled = CgttTarget::new(&base, &map).expect("dims");
        let mut grad = vec![0.0_f64; d];
        let us_tgt = bench_us(100, 60.0, || {
            let lp = pulled.log_density_grad(black_box(&x), black_box(&mut grad));
            black_box((lp, grad[0]));
        });
        println!(
            "MultiDrvCgtt  D={d:>3}: pair={us_pair:>8.3} us/eval | CgttTarget={us_tgt:>8.3} us/eval"
        );
    }

    println!("\n=== 4. End-to-End run_cascade_v06 (4 chains, 250 draws/chain, serial) ===");
    {
        let d = 60;
        let tgt = RotatedFunnelTarget::new(d, 1001);
        let cfg = V06RunConfig {
            n_chains: 4,
            draws_per_chain: 250,
            parallel_chains: false,
            seed: 1001,
            ..V06RunConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade_v06(&tgt, &cfg);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "E2E RotatedFunnel    D=60 : {:>8.1} ms (warm={:>6.1}, samp={:>6.1}, sub_fun={}, cg={})",
            ms,
            out.diagnostics.warmup_seconds * 1e3,
            out.diagnostics.sampling_seconds * 1e3,
            out.diagnostics.subspace_funnel_active,
            out.diagnostics.cond_gaussian_active,
        );
    }
    {
        let d = 60;
        let tgt = RotatedHierarchyTarget::new(d, 1002);
        let cfg = V06RunConfig {
            n_chains: 4,
            draws_per_chain: 250,
            parallel_chains: false,
            seed: 1002,
            ..V06RunConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade_v06(&tgt, &cfg);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "E2E RotatedHierarchy D=60 : {:>8.1} ms (warm={:>6.1}, samp={:>6.1}, sub_fun={}, cg={})",
            ms,
            out.diagnostics.warmup_seconds * 1e3,
            out.diagnostics.sampling_seconds * 1e3,
            out.diagnostics.subspace_funnel_active,
            out.diagnostics.cond_gaussian_active,
        );
    }
    {
        let d = 100;
        let tgt = SasAr1Target::new(d);
        let cfg = V06RunConfig {
            n_chains: 4,
            draws_per_chain: 250,
            parallel_chains: false,
            seed: 1003,
            ..V06RunConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade_v06(&tgt, &cfg);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "E2E sas_ar1          D=100: {:>8.1} ms (warm={:>6.1}, samp={:>6.1}, sub_fun={}, cg={})",
            ms,
            out.diagnostics.warmup_seconds * 1e3,
            out.diagnostics.sampling_seconds * 1e3,
            out.diagnostics.subspace_funnel_active,
            out.diagnostics.cond_gaussian_active,
        );
    }
}

#[test]
fn cond_gaussian_high_dim_above_stack_cap_fd_and_roundtrip_exact() {
    // Exercises `m > 64` (D=100 in release, D=70 in debug -> m=69 > 64) thread-local scratch
    // and fused `W = U V` / `W^T` GEMV.
    let d = if RELEASE { 100 } else { 70 };
    let tgt = RotatedHierarchyTarget::new(d, 5100);
    let warmup = tgt.mouth_warmup(80, 5101);
    let (opt, diag) = CondGaussianTransport::discover_and_fit(&warmup, &mut |z| {
        let mut g = vec![0.0; d];
        let lp = tgt.log_density_grad(z, &mut g);
        Some((lp, g))
    });
    let transport = opt.unwrap_or_else(|| panic!("D={d} CondGaussian fit failed: {diag:?}"));
    let mut rng = Substream::new(5102, PhaseDomain::Pilot, 0, 0);
    let mut u = normals(&mut rng, d);
    u[0] = 0.2 * transport.bound_t();
    let mut x = vec![0.0; d];
    let ld = transport.forward_into(&u, &mut x);
    assert!(ld.is_finite() && x.iter().all(|v| v.is_finite()));

    let mut u_rt = vec![0.0; d];
    transport.inverse_into(&x, &mut u_rt);
    for j in 0..d {
        assert!(
            (u_rt[j] - u[j]).abs() < 1e-8 * (1.0 + u[j].abs()),
            "D={d} roundtrip j={j}: {} vs {}",
            u_rt[j],
            u[j]
        );
    }

    // Exact Richardson-extrapolated central FD check (< 1e-9 relative error) on smooth quadratic
    // log-density pullback.
    let gx: Vec<f64> = x.iter().map(|&v| -0.05 * v).collect();
    let mut gu = vec![0.0; d];
    transport.pullback_grad_into(&u, &gx, &mut gu);
    let eval_f = |pt: &[f64]| {
        let (xp, ldp) = transport.forward(pt);
        -0.025 * dot(&xp, &xp) + ldp
    };
    let h = 1e-4;
    for j in [0, 1, 33, 64, 65, d - 1] {
        let fd_step = |step: f64| {
            let mut up = u.clone();
            let mut um = u.clone();
            up[j] += step;
            um[j] -= step;
            (eval_f(&up) - eval_f(&um)) / (2.0 * step)
        };
        let num = (4.0 * fd_step(0.5 * h) - fd_step(h)) / 3.0;
        let rel = (gu[j] - num).abs() / (1.0 + num.abs());
        assert!(
            rel < 1e-9,
            "D={d} CondGaussian FD j={j}: got={} vs num={num} (rel={rel:.3e})",
            gu[j]
        );
    }
}

#[test]
fn multi_driver_cgtt_high_dim_fd_parity_and_reentrant_scratch() {
    // Exercises `m > 64` (D=100, D=200 in release; D=70 in debug -> m=67 > 64) + nested CgttTarget!
    let cases: &[(usize, usize)] = if RELEASE {
        &[(100, 3), (200, 2)]
    } else {
        &[(70, 3)]
    };
    for &(d, r) in cases {
        let map = build_cgtt(d, r, 6000 + d as u64);
        let mut rng = Substream::new(6100 + d as u64, PhaseDomain::Pilot, 0, 0);
        let x: Vec<f64> = normals(&mut rng, d).into_iter().map(|v| 0.25 * v).collect();
        let (z, lad) = map.forward_latent(&x);
        let x_rt = map.inverse_latent(&z);
        for j in 0..d {
            assert!(
                (x_rt[j] - x[j]).abs() < 1e-11 * (1.0 + x[j].abs()),
                "D={d} CGTT roundtrip j={j}: {} vs {}",
                x_rt[j],
                x[j]
            );
        }

        // Exact reference check against explicit `W_a a + W_b (Q y)` / `Q^T (W_b^T g_z)`.
        let base = FnTarget::new(
            d,
            |v: &[f64]| -0.5 * dot(v, v) - 0.02 * v[0] * v[d - 1],
            |v: &[f64], g: &mut [f64]| {
                for i in 0..v.len() {
                    g[i] = -v[i];
                }
                g[0] -= 0.02 * v[d - 1];
                g[d - 1] -= 0.02 * v[0];
                -0.5 * dot(v, v) - 0.02 * v[0] * v[d - 1]
            },
        );
        let pulled = CgttTarget::new(&base, &map).expect("dims");
        let mut grad = vec![0.0; d];
        let lp = pulled.log_density_grad(&x, &mut grad);
        assert!((lp - (base.log_density(&z) + lad)).abs() < 1e-12);

        // Compare `CgttTarget::log_density_grad` vs standalone `pullback_grad_latent`.
        let mut gz = vec![0.0; d];
        let _ = base.log_density_grad(&z, &mut gz);
        let grad_ref = map.pullback_grad_latent(&x, &gz);
        for j in 0..d {
            assert!(
                (grad[j] - grad_ref[j]).abs() < 1e-13 * (1.0 + grad_ref[j].abs()),
                "D={d} CgttTarget vs pullback_grad j={j}: {} vs {}",
                grad[j],
                grad_ref[j]
            );
        }

        // Richardson-extrapolated central FD check (< 1e-9 relative error).
        let h = 1e-4;
        for j in [0, 1, r, r + 32, d - 1] {
            let fd_step = |step: f64| {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[j] += step;
                xm[j] -= step;
                (pulled.log_density(&xp) - pulled.log_density(&xm)) / (2.0 * step)
            };
            let num = (4.0 * fd_step(0.5 * h) - fd_step(h)) / 3.0;
            let rel = (grad[j] - num).abs() / (1.0 + num.abs());
            assert!(
                rel < 1e-9,
                "D={d} CGTT FD j={j}: got={} vs num={num} (rel={rel:.3e})",
                grad[j]
            );
        }

        // Nested `CgttTarget` wrapping another `CgttTarget`: verifies take/return scratch never
        // panics on re-entrancy!
        if d <= 100 {
            let outer_map = build_cgtt(d, 2, 6999);
            let nested = CgttTarget::new(&pulled, &outer_map).expect("dims");
            let mut g_nested = vec![0.0; d];
            let lp_nested = nested.log_density_grad(&x, &mut g_nested);
            assert!(lp_nested.is_finite() && g_nested.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn subspace_funnel_detects_rotated_funnel_rejects_student_t_and_caps_16_chains() {
    // 1. Genuine rotated funnel is detected and undone cleanly (D=50 in release, D=18 in debug).
    let d = if RELEASE { 50 } else { 18 };
    let n_per = if RELEASE { 200 } else { 100 };
    let tgt = RotatedFunnelTarget::new(d, 7001);
    let chains = tgt.sample_chains(4, n_per, 7002);
    let views: Vec<_> = chains
        .iter()
        .map(|(p, g)| (p.as_slice(), g.as_slice()))
        .collect();
    let found = SubspaceFunnel::fit_with_deadline(&views, None);
    assert_eq!(found.len(), 1, "rotated funnel D={d} must be detected");
    assert_eq!(found[0].n_children(), d - 1);

    // 2. Non-funnel StudentT(5) and Gaussian are strictly rejected.
    let st_chains = sample_student_t_chains(d, 5, 4, n_per, 7003);
    let st_views: Vec<_> = st_chains
        .iter()
        .map(|(p, g)| (p.as_slice(), g.as_slice()))
        .collect();
    assert!(
        SubspaceFunnel::fit_with_deadline(&st_views, None).is_empty(),
        "StudentT(5) D={d} must be rejected"
    );

    let mut rng = Substream::new(7004, PhaseDomain::Pilot, 0, 0);
    let gauss_chains: Vec<Chain> = (0..4)
        .map(|_| {
            (0..n_per)
                .map(|_| {
                    let x = normals(&mut rng, d);
                    let g: Vec<f64> = x.iter().map(|v| -v).collect();
                    (x, g)
                })
                .unzip()
        })
        .collect();
    let g_views: Vec<_> = gauss_chains
        .iter()
        .map(|(p, g)| (p.as_slice(), g.as_slice()))
        .collect();
    assert!(
        SubspaceFunnel::fit_with_deadline(&g_views, None).is_empty(),
        "Gaussian D={d} must be rejected"
    );

    // 3. Oversized 16 chains (3,840 draws in release, 1,920 > 640 in debug) stays fast & deterministic!
    let mc_per = if RELEASE { 240 } else { 120 };
    let mc_chains = tgt.sample_chains(16, mc_per, 7005);
    let mc_views: Vec<_> = mc_chains
        .iter()
        .map(|(p, g)| (p.as_slice(), g.as_slice()))
        .collect();
    let f1 = SubspaceFunnel::fit_with_deadline(&mc_views, None);
    let f2 = SubspaceFunnel::fit_with_deadline(&mc_views, None);
    assert_eq!(
        f1.len(),
        1,
        "16-chain rotated funnel D={d} must be detected"
    );
    assert_eq!(f1[0].n_children(), d - 1);
    assert_eq!(
        f1, f2,
        "multi-chain fit must be bit-identical / deterministic"
    );
}
