//! Hardware-aware baseline & optimization benchmark suite for Cascade v0.6.
//!
//! Measures:
//! 1. Isolated linear algebra & metric microbenchmarks (ns/op, GFLOP/s) at D = 10, 49, 100, 199, 244.
//! 2. White-box funnel (`StructuralPulledTarget`) and Schur (`SchurCollapsedTarget`) wrapper overhead.
//! 3. End-to-end Cascade v0.6 sampling throughput and Amdahl's-law breakdown (target grad time vs
//!    Rust NUTS/WALNUTS/metric/wrapper overhead).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]

use core::hint::black_box;
use core::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use numenomics_algo::nuts::LowRankDiagMetric;
use numenomics_cascade::cascade::engine::schur::{SchurCollapseSpec, SchurCollapsedTarget};
use numenomics_cascade::cascade::engine::whitebox::StructuralPulledTarget;
use numenomics_cascade::cascade::engine::{CascadeConfig, run_cascade, run_cascade_with_model};
use numenomics_cascade::linalg;
use numenomics_cascade::target::Target;
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
use numenomics_ir::schema::VarType;
use numenomics_ir::{CompiledScalarExpr, ModelGraph};

const DIMS: [usize; 5] = [10, 49, 100, 199, 244];

fn bench_ns(min_iters: usize, target_ms: f64, mut f: impl FnMut()) -> (f64, usize) {
    // Warmup
    for _ in 0..min_iters.clamp(4, 64) {
        f();
    }
    let mut iters = min_iters;
    loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        if elapsed_ns >= target_ms * 1e6 || iters >= 50_000_000 {
            return (elapsed_ns / (iters as f64), iters);
        }
        let scale = ((target_ms * 1e6) / elapsed_ns.max(1.0)).clamp(2.0, 16.0);
        iters = ((iters as f64) * scale) as usize;
    }
}

fn make_spd_cholesky(d: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let mut a = vec![0.0_f64; d * d];
    for i in 0..d {
        a[i * d + i] = (d as f64) + 2.0;
        for j in 0..i {
            let v = 0.05 * rng.normal_f64();
            a[i * d + j] = v;
            a[j * d + i] = v;
        }
    }
    let mut l = a.clone();
    numenomics_ir::linalg::cholesky_f64(&mut l, d).expect("spd cholesky");
    (a, l)
}

fn bench_linalg_micro() {
    println!("\n=== PART 1: Isolated Linalg Microbenchmarks (single-core) ===");
    println!(
        "{:>5} | {:>12} {:>9} | {:>12} {:>9} | {:>12} {:>9} | {:>12} | {:>12}",
        "D",
        "dot(ns)",
        "GFLOP/s",
        "matvec(ns)",
        "GFLOP/s",
        "chol(us)",
        "GFLOP/s",
        "trsvL(ns)",
        "trsvLT(ns)"
    );
    println!("{}", "-".repeat(106));

    for &d in &DIMS {
        let mut rng = Substream::new(42, PhaseDomain::Pilot, d as u32, 0);
        let a: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let b: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let (mat, chol) = make_spd_cholesky(d, 100 + d as u64);

        let (dot_ns, _) = bench_ns(2000, 40.0, || {
            black_box(simd::dot(black_box(&a), black_box(&b)));
        });
        let dot_gflops = (2.0 * d as f64) / dot_ns;

        let (mv_ns, _) = bench_ns(200, 40.0, || {
            black_box(linalg::matvec(black_box(&mat), d, d, black_box(&a)));
        });
        let mv_gflops = (2.0 * (d * d) as f64) / mv_ns;

        let mut scratch = mat.clone();
        let (chol_ns, _) = bench_ns(20, 40.0, || {
            scratch.copy_from_slice(&mat);
            numenomics_ir::linalg::cholesky_f64(black_box(&mut scratch), d).unwrap();
        });
        let chol_gflops = ((d * d * d) as f64 / 3.0) / chol_ns;

        let mut rhs = b.clone();
        let (trsv_l_ns, _) = bench_ns(200, 40.0, || {
            rhs.copy_from_slice(&b);
            linalg::solve_lower(black_box(&chol), d, black_box(&mut rhs));
        });

        let (trsv_lt_ns, _) = bench_ns(200, 40.0, || {
            rhs.copy_from_slice(&b);
            linalg::solve_upper_t(black_box(&chol), d, black_box(&mut rhs));
        });

        println!(
            "{d:>5} | {dot_ns:>12.2} {dot_gflops:>9.2} | {mv_ns:>12.1} {mv_gflops:>9.2} | {:>12.2} {chol_gflops:>9.2} | {trsv_l_ns:>12.1} | {trsv_lt_ns:>12.1}",
            chol_ns * 1e-3
        );
    }
}

fn bench_metric_micro() {
    println!("\n=== PART 2: LowRankDiagMetric Hot Kernels (single-core) ===");
    println!(
        "{:>5} {:<12} | {:>12} | {:>12} | {:>12} | {:>12}",
        "D", "Kind", "inv_mass(ns)", "kin_E(ns)", "sample_p(ns)", "fit(ms)"
    );
    println!("{}", "-".repeat(78));

    for &d in &DIMS {
        let mut rng = Substream::new(777, PhaseDomain::Pilot, d as u32, 0);
        let diag: Vec<f64> = (0..d).map(|i| 0.5 + ((i % 7) as f64) * 0.2).collect();
        let p: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let mut out = vec![0.0_f64; d];

        // 1. Diagonal
        let m_diag = LowRankDiagMetric::diagonal(&diag);
        let (im_ns, _) = bench_ns(1000, 30.0, || {
            m_diag.apply_inv_mass(black_box(&p), black_box(&mut out));
        });
        let (ke_ns, _) = bench_ns(1000, 30.0, || {
            black_box(m_diag.kinetic_energy(black_box(&p)));
        });
        let mut sm_rng = Substream::new(888, PhaseDomain::Production, d as u32, 0);
        let (sp_ns, _) = bench_ns(500, 30.0, || {
            m_diag.sample_momentum(&mut sm_rng, black_box(&mut out));
        });
        println!(
            "{d:>5} {:<12} | {im_ns:>12.1} | {ke_ns:>12.1} | {sp_ns:>12.1} | {:>12}",
            "diag", "-"
        );

        // Synthetic correlated history for fitting benchmarks
        let n_hist = (6 * d).clamp(400, 800);
        let mut pos_hist = Vec::with_capacity(n_hist);
        let mut grad_hist = Vec::with_capacity(n_hist);
        for _ in 0..n_hist {
            let mut q = vec![0.0_f64; d];
            let mut g = vec![0.0_f64; d];
            let common = rng.normal_f64();
            for j in 0..d {
                let v = 0.7 * common + 0.3 * rng.normal_f64();
                q[j] = v;
                g[j] = -v * (1.0 + 0.1 * ((j % 5) as f64));
            }
            pos_hist.push(q);
            grad_hist.push(g);
        }

        // 2. Dense (for D <= 199)
        if d <= 199 {
            let (_a, l) = make_spd_cholesky(d, 200 + d as u64);
            let m_dense = LowRankDiagMetric::from_dense_cholesky(&diag, &l);
            let (im_ns, _) = bench_ns(200, 30.0, || {
                m_dense.apply_inv_mass(black_box(&p), black_box(&mut out));
            });
            let (ke_ns, _) = bench_ns(200, 30.0, || {
                black_box(m_dense.kinetic_energy(black_box(&p)));
            });
            let (sp_ns, _) = bench_ns(200, 30.0, || {
                m_dense.sample_momentum(&mut sm_rng, black_box(&mut out));
            });
            let (fit_ns, _) = bench_ns(3, 50.0, || {
                black_box(LowRankDiagMetric::fit_dense_fisher_from_history(
                    black_box(&pos_hist),
                    black_box(&grad_hist),
                    black_box(&diag),
                ));
            });
            println!(
                "{d:>5} {:<12} | {im_ns:>12.1} | {ke_ns:>12.1} | {sp_ns:>12.1} | {:>12.2}",
                "dense",
                fit_ns * 1e-6
            );
        }

        // 3. BdLr / DPLR (rank up to 36)
        let k = 36.min(d / 2).max(2);
        let basis: Vec<Vec<f64>> = (0..k)
            .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
            .collect();
        let eig_delta: Vec<f64> = (0..k)
            .map(|i| if i % 2 == 0 { 4.0 } else { -0.7 })
            .collect();
        let m_lr = LowRankDiagMetric::from_parts(&diag, basis, &eig_delta);
        let (im_ns, _) = bench_ns(200, 30.0, || {
            m_lr.apply_inv_mass(black_box(&p), black_box(&mut out));
        });
        let (ke_ns, _) = bench_ns(200, 30.0, || {
            black_box(m_lr.kinetic_energy(black_box(&p)));
        });
        let (sp_ns, _) = bench_ns(200, 30.0, || {
            m_lr.sample_momentum(&mut sm_rng, black_box(&mut out));
        });
        let (fit_ns, _) = bench_ns(3, 50.0, || {
            black_box(LowRankDiagMetric::fit_block_diag_low_rank_with_budget(
                black_box(&pos_hist),
                black_box(&grad_hist),
                black_box(&diag),
                36,
                0.25,
            ));
        });
        println!(
            "{d:>5} {:<12} | {im_ns:>12.1} | {ke_ns:>12.1} | {sp_ns:>12.1} | {:>12.2}",
            format!("dplr(k={k})"),
            fit_ns * 1e-6
        );
    }
}

/// Hierarchical conditional Gaussian + funnel model:
/// `u_0 ~ N(0, 1)`, `u_1 ~ N(0, 1)`, `w_i | u_0, u_1 ~ N(u_0, exp(u_1))`, `y_i | w_i ~ N(w_i, sigma_y)`.
struct HierFunnelTarget {
    b: usize,
    y: Vec<f64>,
    inv_sy2: f64,
}

impl HierFunnelTarget {
    fn new(b: usize) -> Self {
        let mut rng = Substream::new(12345, PhaseDomain::Pilot, b as u32, 0);
        let y = (0..b).map(|_| rng.normal_f64() * 0.8 + 0.3).collect();
        Self {
            b,
            y,
            inv_sy2: 1.0 / (0.75 * 0.75),
        }
    }

    fn build_model_graph(&self) -> ModelGraph {
        let mut g = FactorGraph::new();
        let u_blk = g.add_block("u", VarType::Continuous, &[2], false).unwrap();
        let w_blk = g
            .add_block("w", VarType::Continuous, &[self.b], false)
            .unwrap();
        let u0 = g.var(u_blk, 0);
        let u1 = g.var(u_blk, 1);
        g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
            .unwrap();
        g.add_factor("p1", FactorKind::StdNormal, core::slice::from_ref(&u1))
            .unwrap();
        let sig = u1.clone().exp();
        for i in 0..self.b {
            let wi = g.var(w_blk, i);
            g.add_factor(
                format!("w_{i}"),
                FactorKind::Normal,
                &[wi.clone(), u0.clone(), sig.clone()],
            )
            .unwrap();
            g.add_factor(
                format!("y_{i}"),
                FactorKind::Normal,
                &[Expr::c(self.y[i]), wi, Expr::c(0.75)],
            )
            .unwrap();
        }
        ModelGraph::from_factor_graph("bench", g)
    }

    fn build_schur_spec(&self) -> (SchurCollapseSpec, Vec<CompiledScalarExpr>) {
        let d = 2 + self.b;
        let elim: Vec<usize> = (2..d).collect();
        let core = vec![0, 1];
        let support: Vec<(usize, usize)> = (0..self.b).map(|i| (i, i)).collect();
        let colors = vec![0; self.b];
        let spec = SchurCollapseSpec::new(d, elim, core, support, colors, 1, vec![1], 1, 0)
            .expect("valid schur spec");
        // H_{ii}(u) = exp(-2 * u_1) + inv_sy2
        let prec_expr = CompiledScalarExpr::from_expr(
            &((Expr::c(-2.0) * Expr::Slot(1)).exp() + Expr::c(self.inv_sy2)),
        );
        let exprs = vec![prec_expr; self.b];
        (spec, exprs)
    }
}

impl Target for HierFunnelTarget {
    fn dim(&self) -> usize {
        2 + self.b
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.dim()];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let u0 = x[0];
        let u1 = x[1];
        let tau = (-2.0 * u1).exp();
        let mut lp = -0.5 * (u0 * u0 + u1 * u1) - (self.b as f64) * u1;
        let mut g0 = -u0;
        let mut g1 = -u1 - (self.b as f64);
        for i in 0..self.b {
            let wi = x[2 + i];
            let diff = wi - u0;
            let resid = self.y[i] - wi;
            lp -= 0.5 * tau * diff * diff + 0.5 * self.inv_sy2 * resid * resid;
            g0 += tau * diff;
            g1 += tau * diff * diff;
            grad[2 + i] = -tau * diff + self.inv_sy2 * resid;
        }
        grad[0] = g0;
        grad[1] = g1;
        lp
    }
}

/// Non-Gaussian correlated Sinh-Arcsinh AR(1) target for Adaptive-WALNUTS benchmarking.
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
        let mut y = [0.0_f64; 256];
        let mut ch = [0.0_f64; 256];
        let mut th = [0.0_f64; 256];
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

/// Instrumented target measuring cumulative time spent inside inner `log_density` / `log_density_grad`.
struct TimedTarget<'a, T: Target + ?Sized> {
    inner: &'a T,
    eval_ns: AtomicU64,
    eval_calls: AtomicU64,
}

impl<'a, T: Target + ?Sized> TimedTarget<'a, T> {
    fn new(inner: &'a T) -> Self {
        Self {
            inner,
            eval_ns: AtomicU64::new(0),
            eval_calls: AtomicU64::new(0),
        }
    }
    fn eval_ms(&self) -> f64 {
        (self.eval_ns.load(Ordering::Relaxed) as f64) * 1e-6
    }
    fn calls(&self) -> u64 {
        self.eval_calls.load(Ordering::Relaxed)
    }
}

impl<T: Target + ?Sized> Target for TimedTarget<'_, T> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        let t0 = Instant::now();
        let v = self.inner.log_density(x);
        self.eval_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.eval_calls.fetch_add(1, Ordering::Relaxed);
        v
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let t0 = Instant::now();
        let v = self.inner.log_density_grad(x, grad);
        self.eval_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.eval_calls.fetch_add(1, Ordering::Relaxed);
        v
    }
    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }
}

fn bench_whitebox_and_schur_micro() {
    println!("\n=== PART 3: White-Box Funnel & Schur Wrapper Microbenchmarks (single-core) ===");
    println!(
        "{:>5} | {:>12} | {:>12} | {:>12} | {:>12}",
        "D", "raw_grad(ns)", "funnel(ns)", "schur_sym(ns)", "funnel_ovhd"
    );
    println!("{}", "-".repeat(66));

    for &d in &DIMS {
        let b = d - 2;
        let target = HierFunnelTarget::new(b);
        let mg = target.build_model_graph();
        let pulled = StructuralPulledTarget::from_model_graph(&target, &mg, false, true);
        let (spec, exprs) = target.build_schur_spec();
        let mut schur = SchurCollapsedTarget::new_exact_secant(&target, spec);
        let (ok, _) = schur.try_enable_symbolic_diag_prec(exprs);
        assert!(ok, "symbolic diag prec should verify");

        let mut rng = Substream::new(314, PhaseDomain::Pilot, d as u32, 0);
        let x: Vec<f64> = (0..d).map(|_| rng.normal_f64() * 0.5).collect();
        let mut g = vec![0.0_f64; d];
        let u = [0.2, -0.3];
        let mut gu = [0.0_f64; 2];

        let (raw_ns, _) = bench_ns(500, 30.0, || {
            black_box(target.log_density_grad(black_box(&x), black_box(&mut g)));
        });
        let (fun_ns, _) = bench_ns(200, 30.0, || {
            black_box(pulled.log_density_grad(black_box(&x), black_box(&mut g)));
        });
        let (sch_ns, _) = bench_ns(200, 30.0, || {
            black_box(schur.log_density_grad(black_box(&u), black_box(&mut gu)));
        });

        println!(
            "{d:>5} | {raw_ns:>12.1} | {fun_ns:>12.1} | {sch_ns:>12.1} | {:>10.1}ns",
            fun_ns - raw_ns
        );
    }
}

fn bench_e2e_v06() {
    println!("\n=== PART 4: End-to-End Cascade Profile (serial 4 chains, 250 draws/chain) ===");
    println!(
        "{:<22} {:>4} | {:>7} {:>7} {:>7} {:>5} | {:>7} {:>7} | {:>7} {:>7} | {:<12}",
        "Scenario",
        "D",
        "wall_ms",
        "grad_ms",
        "rust_ms",
        "rust%",
        "warm_ms",
        "samp_ms",
        "evals",
        "rust/ev",
        "metric"
    );
    println!("{}", "-".repeat(118));

    for &d in &DIMS {
        let raw = SasAr1Target::new(d);
        let timed = TimedTarget::new(&raw);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            parallel_chains: false,
            seed: 2026 + d as u64,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&timed, &cfg);
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let grad_ms = timed.eval_ms();
        let rust_ms = (wall_ms - grad_ms).max(0.0);
        let calls = timed.calls().max(1);
        let metric_str = if out.diagnostics.metric_dense {
            format!("dense(w{})", out.diagnostics.walnuts_max_halvings)
        } else if out.diagnostics.metric_rank > 0 || out.diagnostics.metric_num_blocks > 0 {
            format!(
                "b{}r{}w{}",
                out.diagnostics.metric_num_blocks,
                out.diagnostics.metric_rank,
                out.diagnostics.walnuts_max_halvings
            )
        } else {
            format!("diag(w{})", out.diagnostics.walnuts_max_halvings)
        };
        println!(
            "{:<22} {d:>4} | {wall_ms:>7.1} {grad_ms:>7.1} {rust_ms:>7.1} {:>4.1}% | {:>7.1} {:>7.1} | {calls:>7} {:>7.0} | {:<12}",
            "sas_ar1_blackbox",
            100.0 * rust_ms / wall_ms.max(1e-6),
            out.diagnostics.warmup_seconds * 1e3,
            out.diagnostics.sampling_seconds * 1e3,
            (rust_ms * 1e6) / (calls as f64),
            metric_str
        );
    }

    for &d in &[49_usize, 100, 199, 244] {
        let raw = HierFunnelTarget::new(d - 2);
        let mg = raw.build_model_graph();
        // 1. White-box Funnel (Schur disabled)
        {
            let timed = TimedTarget::new(&raw);
            let cfg = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 250,
                parallel_chains: false,
                seed: 3026 + d as u64,
                enable_whitebox_schur: false,
                ..CascadeConfig::default()
            };
            let t0 = Instant::now();
            let out = run_cascade_with_model(&timed, Some(&mg), &cfg);
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let grad_ms = timed.eval_ms();
            let rust_ms = (wall_ms - grad_ms).max(0.0);
            let calls = timed.calls().max(1);
            let tag = format!("wb_fun({})", out.diagnostics.whitebox_funnel_edges);
            println!(
                "{:<22} {d:>4} | {wall_ms:>7.1} {grad_ms:>7.1} {rust_ms:>7.1} {:>4.1}% | {:>7.1} {:>7.1} | {calls:>7} {:>7.0} | {:<12}",
                "hier_funnel_whitebox",
                100.0 * rust_ms / wall_ms.max(1e-6),
                out.diagnostics.warmup_seconds * 1e3,
                out.diagnostics.sampling_seconds * 1e3,
                (rust_ms * 1e6) / (calls as f64),
                tag
            );
        }
        // 2. White-box Schur (enabled)
        {
            let timed = TimedTarget::new(&raw);
            let cfg = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 250,
                parallel_chains: false,
                seed: 4026 + d as u64,
                enable_whitebox_schur: true,
                ..CascadeConfig::default()
            };
            let t0 = Instant::now();
            let out = run_cascade_with_model(&timed, Some(&mg), &cfg);
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let grad_ms = timed.eval_ms();
            let rust_ms = (wall_ms - grad_ms).max(0.0);
            let calls = timed.calls().max(1);
            let tag = format!("schur(-{})", out.diagnostics.whitebox_schur_eliminated);
            println!(
                "{:<22} {d:>4} | {wall_ms:>7.1} {grad_ms:>7.1} {rust_ms:>7.1} {:>4.1}% | {:>7.1} {:>7.1} | {calls:>7} {:>7.0} | {:<12}",
                "hier_schur_whitebox",
                100.0 * rust_ms / wall_ms.max(1e-6),
                out.diagnostics.warmup_seconds * 1e3,
                out.diagnostics.sampling_seconds * 1e3,
                (rust_ms * 1e6) / (calls as f64),
                tag
            );
        }
    }
}

fn main() {
    println!("Cascade Hardware-Aware Profile Benchmark");
    #[cfg(target_arch = "x86_64")]
    println!(
        "CPU features detected: avx2={} fma={}",
        std::is_x86_feature_detected!("avx2"),
        std::is_x86_feature_detected!("fma")
    );
    bench_linalg_micro();
    bench_metric_micro();
    bench_whitebox_and_schur_micro();
    bench_e2e_v06();
}
