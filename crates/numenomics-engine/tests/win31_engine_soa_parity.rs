//! Win #31 parity, adversarial, and benchmark suite for `EngineSoaBackend` and
//! `run_persistent_chees_hmc_soa`.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use core::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_engine::EngineSoaBackend;
use numenomics_gpu::vnext_soa::{
    AnisotropicGaussianTarget, CheesHmcSoaConfig, ForcePrecisionMode, SoaParticleBuffer, SoaTarget,
    run_persistent_chees_hmc_soa,
};
use numenomics_vnext::{SoaBackend, Target};

struct GaussTarget {
    mean: Vec<f64>,
    inv_var: Vec<f64>,
}

impl GaussTarget {
    fn new(d: usize) -> Self {
        #[allow(clippy::cast_precision_loss)]
        Self {
            mean: (0..d).map(|i| 0.1 * (i as f64)).collect(),
            inv_var: (0..d).map(|i| 1.0 + 0.25 * ((i % 7) as f64)).collect(),
        }
    }
}

impl Target for GaussTarget {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut lp = 0.0;
        for i in 0..self.mean.len() {
            let diff = x[i] - self.mean[i];
            lp -= 0.5 * self.inv_var[i] * diff * diff;
        }
        lp
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let mut lp = 0.0;
        for i in 0..self.mean.len() {
            let diff = x[i] - self.mean[i];
            let iv = self.inv_var[i];
            lp -= 0.5 * iv * diff * diff;
            grad[i] = -iv * diff;
        }
        lp
    }
}

struct Ar1Target {
    d: usize,
    rho: f64,
}

impl Target for Ar1Target {
    fn dim(&self) -> usize {
        self.d
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let inv_s2 = 1.0 / (1.0 - self.rho * self.rho);
        let mut lp = -0.5 * x[0] * x[0];
        for i in 1..self.d {
            let r = x[i] - self.rho * x[i - 1];
            lp -= 0.5 * inv_s2 * r * r;
        }
        lp
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let inv_s2 = 1.0 / (1.0 - self.rho * self.rho);
        let mut lp = -0.5 * x[0] * x[0];
        grad.fill(0.0);
        grad[0] = -x[0];
        for i in 1..self.d {
            let r = x[i] - self.rho * x[i - 1];
            lp -= 0.5 * inv_s2 * r * r;
            grad[i] -= inv_s2 * r;
            grad[i - 1] += inv_s2 * self.rho * r;
        }
        lp
    }
}

struct LogRegTarget {
    x_mat: Vec<f64>,
    y: Vec<f64>,
    n_obs: usize,
    d: usize,
}

impl LogRegTarget {
    fn synthetic(n_obs: usize, d: usize, seed: u64) -> Self {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
        let mut x_mat = vec![0.0; n_obs * d];
        for v in &mut x_mat {
            *v = rng.normal_f64() * 0.25;
        }
        let mut y = vec![0.0; n_obs];
        for i in 0..n_obs {
            let mut eta = 0.0;
            for j in 0..d {
                eta += x_mat[i * d + j] * if j % 2 == 0 { 0.4 } else { -0.3 };
            }
            let p = 1.0 / (1.0 + (-eta).exp());
            y[i] = if rng.uniform_f64() < p { 1.0 } else { 0.0 };
        }
        Self { x_mat, y, n_obs, d }
    }
}

impl Target for LogRegTarget {
    fn dim(&self) -> usize {
        self.d
    }

    fn log_density(&self, beta: &[f64]) -> f64 {
        let mut lp = -0.5 * beta.iter().map(|b| b * b).sum::<f64>();
        for i in 0..self.n_obs {
            let row = &self.x_mat[i * self.d..(i + 1) * self.d];
            let mut eta = 0.0;
            for j in 0..self.d {
                eta += row[j] * beta[j];
            }
            let log1p_exp = if eta > 0.0 {
                eta + (-eta).exp().ln_1p()
            } else {
                eta.exp().ln_1p()
            };
            lp += self.y[i] * eta - log1p_exp;
        }
        lp
    }

    fn log_density_grad(&self, beta: &[f64], grad: &mut [f64]) -> f64 {
        let mut lp = 0.0;
        for j in 0..self.d {
            lp -= 0.5 * beta[j] * beta[j];
            grad[j] = -beta[j];
        }
        for i in 0..self.n_obs {
            let row = &self.x_mat[i * self.d..(i + 1) * self.d];
            let mut eta = 0.0;
            for j in 0..self.d {
                eta += row[j] * beta[j];
            }
            let log1p_exp = if eta > 0.0 {
                eta + (-eta).exp().ln_1p()
            } else {
                eta.exp().ln_1p()
            };
            lp += self.y[i] * eta - log1p_exp;
            let p = 1.0 / (1.0 + (-eta).exp());
            let resid = self.y[i] - p;
            for j in 0..self.d {
                grad[j] += resid * row[j];
            }
        }
        lp
    }
}

/// Reference uncached adapter mimicking the original `n_steps = 1` wrapper loop.
struct RefSoaAdapter<'a> {
    target: &'a dyn Target,
}

impl SoaTarget for RefSoaAdapter<'_> {
    fn dim(&self) -> usize {
        self.target.dim()
    }

    fn eval_soa(
        &self,
        q_buf: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let dim = q_buf.dim();
        let n_particles = q_buf.n_particles();
        let mut pos = vec![0.0_f64; dim];
        let mut grad = vec![0.0_f64; dim];
        for (particle, lp_slot) in logp_out.iter_mut().enumerate().take(n_particles) {
            for (coord, x_slot) in pos.iter_mut().enumerate().take(dim) {
                *x_slot = q_buf.get(coord, particle);
            }
            let lp = self.target.log_density_grad(&pos, &mut grad);
            *lp_slot = lp;
            for (coord, &gv) in grad.iter().enumerate().take(dim) {
                grad_out.set(coord, particle, if lp.is_finite() { gv } else { 0.0 });
            }
        }
    }
}

fn reference_single_step_loop(
    target: &dyn Target,
    inits: &[Vec<f64>],
    n_steps: usize,
    n_leapfrog: usize,
    step_size: f64,
    inv_mass_diag: &[f64],
    seed: u64,
) -> (Vec<Vec<Vec<f64>>>, f64) {
    let n_chains = inits.len();
    let dim = target.dim();
    if n_chains == 0 || dim == 0 || n_steps == 0 {
        return (vec![Vec::new(); n_chains], 0.0);
    }
    let mut q_buf = SoaParticleBuffer::with_default_align(dim, n_chains).unwrap();
    let mut p_buf = SoaParticleBuffer::with_default_align(dim, n_chains).unwrap();
    for (chain_idx, init) in inits.iter().enumerate() {
        for (coord, &val) in init.iter().enumerate() {
            q_buf.set(coord, chain_idx, val);
        }
    }
    let adapter = RefSoaAdapter { target };
    let mut chains = vec![Vec::with_capacity(n_steps); n_chains];
    let mut total_accept = 0.0_f64;
    for step in 0..n_steps {
        let cfg = CheesHmcSoaConfig {
            n_steps: 1,
            n_leapfrog: n_leapfrog.max(1),
            step_size,
            momentum_persistence: 0.0,
            halton_jitter: true,
            inv_mass_diag: inv_mass_diag.to_vec(),
            force_precision: ForcePrecisionMode::Fp64,
            seed,
            step_offset: step as u64,
        };
        let res = run_persistent_chees_hmc_soa(&adapter, &mut q_buf, &mut p_buf, &cfg).unwrap();
        total_accept += res.accept_rate;
        for (chain_idx, chain) in chains.iter_mut().enumerate() {
            let mut draw = Vec::with_capacity(dim);
            for coord in 0..dim {
                draw.push(q_buf.get(coord, chain_idx));
            }
            chain.push(draw);
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let mean_accept = total_accept / (n_steps as f64);
    (chains, mean_accept)
}

fn make_inits(n: usize, d: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 1, 0);
    (0..n)
        .map(|_| (0..d).map(|_| rng.normal_f64() * 0.5).collect())
        .collect()
}

/// Parity of persistent `EngineSoaBackend::run_chees_soa` against the uncached `n_steps = 1`
/// reference loop across `n in {1, 3, 16, 32}`, `d in {1, 2, 16}`, `n_steps in {0, 1, 10}`,
/// and `L in {1, 4}`.
#[test]
fn engine_soa_persistent_matches_single_step_reference() {
    let backend = EngineSoaBackend::fp64();
    let cases: &[(usize, usize, usize, usize)] = &[
        (1, 1, 0, 1),
        (1, 1, 1, 1),
        (1, 1, 10, 4),
        (3, 2, 10, 1),
        (3, 16, 1, 4),
        (16, 2, 10, 4),
        (16, 16, 0, 4),
        (32, 16, 10, 4),
    ];

    for &(n, d, n_steps, n_leap) in cases {
        let target = GaussTarget::new(d);
        let inits = make_inits(n, d, 3100 + (n as u64) * 31 + (d as u64));
        #[allow(clippy::cast_precision_loss)]
        let inv_mass: Vec<f64> = (0..d).map(|i| 0.5 + 0.1 * (i as f64)).collect();
        let seed = 9001 + (n_steps as u64) * 7 + (n_leap as u64);

        let got = backend
            .run_chees_soa(&target, &inits, n_steps, n_leap, 0.15, &inv_mass, seed)
            .expect("EngineSoaBackend::run_chees_soa must succeed");
        let (ref_chains, ref_accept) =
            reference_single_step_loop(&target, &inits, n_steps, n_leap, 0.15, &inv_mass, seed);

        assert_eq!(got.chains.len(), ref_chains.len());
        assert!(
            (got.mean_accept - ref_accept).abs() <= 1e-14,
            "case ({n},{d},{n_steps},{n_leap}): accept {} vs {}",
            got.mean_accept,
            ref_accept
        );
        let mut max_diff = 0.0_f64;
        for c in 0..n {
            assert_eq!(got.chains[c].len(), n_steps);
            for t in 0..n_steps {
                for j in 0..d {
                    let diff = (got.chains[c][t][j] - ref_chains[c][t][j]).abs();
                    max_diff = max_diff.max(diff);
                }
            }
        }
        assert!(
            max_diff <= 1e-14,
            "case ({n},{d},{n_steps},{n_leap}): max_diff = {max_diff:.3e}"
        );
    }

    // Invalid init length must still return an error even when n_steps == 0.
    let target = GaussTarget::new(4);
    assert!(
        backend
            .run_chees_soa(&target, &[vec![0.0; 3]], 0, 2, 0.1, &[1.0; 4], 1)
            .is_err()
    );
}

/// Target that returns `-inf` (outside support) when `|x_0| > 0.35`, `NaN` when `x_1 > 0.6`,
/// and a finite Gaussian inside the safe box. Verifies clean MH rejection and zero `NaN`
/// propagation.
struct AdversarialBoundaryTarget {
    d: usize,
    evals: AtomicUsize,
}

impl Target for AdversarialBoundaryTarget {
    fn dim(&self) -> usize {
        self.d
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if x.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        if x[0].abs() > 0.35 {
            return f64::NEG_INFINITY;
        }
        if self.d > 1 && x[1] > 0.6 {
            return f64::NAN;
        }
        -0.5 * x.iter().map(|v| v * v).sum::<f64>()
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.evals.fetch_add(1, Ordering::Relaxed);
        if x.iter().any(|v| !v.is_finite()) {
            grad.fill(f64::NAN);
            return f64::NEG_INFINITY;
        }
        if x[0].abs() > 0.35 {
            grad.fill(f64::INFINITY);
            return f64::NEG_INFINITY;
        }
        if self.d > 1 && x[1] > 0.6 {
            grad.fill(f64::NAN);
            return f64::NAN;
        }
        let mut lp = 0.0;
        for (xi, gi) in x.iter().zip(grad.iter_mut()) {
            lp -= 0.5 * xi * xi;
            *gi = -xi;
        }
        lp
    }
}

#[test]
fn engine_soa_rejects_outside_support_and_nan_without_contamination() {
    let target = AdversarialBoundaryTarget {
        d: 4,
        evals: AtomicUsize::new(0),
    };
    let inits: Vec<Vec<f64>> = (0..12).map(|_| vec![0.0, 0.0, 0.0, 0.0]).collect();
    let backend = EngineSoaBackend::fp64();
    // Large step size forces frequent excursions into the `-inf` / `NaN` regions.
    let out = backend
        .run_chees_soa(&target, &inits, 12, 4, 1.2, &[1.0; 4], 4242)
        .expect("adversarial boundary target must not error");

    assert_eq!(out.chains.len(), 12);
    for (c, chain) in out.chains.iter().enumerate() {
        assert_eq!(chain.len(), 12);
        for (t, draw) in chain.iter().enumerate() {
            assert!(
                draw.iter().all(|v| v.is_finite()),
                "chain {c} step {t} had non-finite draw: {draw:?}"
            );
            assert!(
                draw[0].abs() <= 0.35,
                "chain {c} step {t} accepted outside-support x0={}",
                draw[0]
            );
            assert!(
                draw[1] <= 0.6,
                "chain {c} step {t} accepted NaN-region x1={}",
                draw[1]
            );
        }
    }
    // Verify persistent state caching saved target evaluations compared to `n_steps = 1` loop:
    // persistent does `1 + sum_t L_t` batches vs uncached `n_steps + sum_t L_t`.
    let total_evals = target.evals.load(Ordering::Relaxed);
    assert!(
        total_evals < 12 * (12 * 5),
        "unexpected eval count {total_evals}"
    );
}

/// Target that spends >250 us on a batch of 16 particles so `TargetSoaAdapter` activates
/// its chunked Rayon parallel mode on multi-thread pools, while a 1-thread pool stays serial.
struct HeavyComputeTarget {
    d: usize,
    inner_iters: usize,
}

impl Target for HeavyComputeTarget {
    fn dim(&self) -> usize {
        self.d
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0; self.d];
        self.log_density_grad(x, &mut g)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let mut acc = 0.0_f64;
        for k in 0..self.inner_iters {
            #[allow(clippy::cast_precision_loss)]
            let shift = 1e-4 * (k as f64);
            for &xi in x {
                acc += (xi + shift).sin() * 1e-9;
            }
        }
        let mut lp = acc;
        for (i, (&xi, gi)) in x.iter().zip(grad.iter_mut()).enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let iv = 1.0 + 0.05 * (i as f64);
            lp -= 0.5 * iv * xi * xi;
            *gi = -iv * xi + acc * 1e-6;
        }
        lp
    }
}

#[test]
fn target_soa_adapter_serial_vs_parallel_bit_identical() {
    let target = HeavyComputeTarget {
        d: 8,
        inner_iters: 600,
    };
    let inits = make_inits(16, 8, 555);
    let inv_mass = vec![1.0; 8];
    let backend = EngineSoaBackend::fp64();

    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread pool");
    let parallel_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4-thread pool");

    let out_serial = serial_pool
        .install(|| backend.run_chees_soa(&target, &inits, 6, 3, 0.15, &inv_mass, 777))
        .expect("serial run");
    let out_parallel = parallel_pool
        .install(|| backend.run_chees_soa(&target, &inits, 6, 3, 0.15, &inv_mass, 777))
        .expect("parallel run");

    assert_eq!(
        out_serial.mean_accept.to_bits(),
        out_parallel.mean_accept.to_bits()
    );
    for c in 0..16 {
        for t in 0..6 {
            for j in 0..8 {
                assert_eq!(
                    out_serial.chains[c][t][j].to_bits(),
                    out_parallel.chains[c][t][j].to_bits(),
                    "bit mismatch at chain={c} step={t} coord={j}"
                );
            }
        }
    }
}

#[test]
#[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_win31_engine_soa() {
    let backend = EngineSoaBackend::fp64();

    // 1. Direct `run_persistent_chees_hmc_soa` (n=32, d=16, steps=200, L=4)
    {
        let (n, d, steps, l) = (32, 16, 200, 4);
        let target = AnisotropicGaussianTarget {
            mean: vec![0.25; d],
            inv_var: (0..d)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        1.0 + 0.1 * (i as f64)
                    }
                })
                .collect(),
        };
        let cfg = CheesHmcSoaConfig {
            n_steps: steps,
            n_leapfrog: l,
            step_size: 0.15,
            momentum_persistence: 0.0,
            halton_jitter: true,
            inv_mass_diag: vec![1.0; d],
            force_precision: ForcePrecisionMode::Fp64,
            seed: 42,
            step_offset: 0,
        };
        let inits = make_inits(n, d, 10);
        let mut q0 = SoaParticleBuffer::with_default_align(d, n).unwrap();
        for (p, row) in inits.iter().enumerate() {
            q0.write_particle(p, row).unwrap();
        }
        let p0 = SoaParticleBuffer::with_default_align(d, n).unwrap();
        for _ in 0..2 {
            let mut q = q0.clone();
            let mut p = p0.clone();
            black_box(run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg).unwrap());
        }
        let iters = 10;
        let t0 = Instant::now();
        let mut acc = 0.0;
        for _ in 0..iters {
            let mut q = q0.clone();
            let mut p = p0.clone();
            let r = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg).unwrap();
            acc += r.accept_rate;
            black_box(q.get(0, 0));
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(iters);
        println!(
            "direct_chees_soa (n=32,d=16,steps=200,L=4): {ms:.3} ms (accept={:.4})",
            acc / f64::from(iters)
        );
    }

    // 2. EngineSoaBackend::run_chees_soa cases
    let run_backend_case = |label: &str,
                            target: &dyn Target,
                            n: usize,
                            steps: usize,
                            l: usize,
                            step_size: f64,
                            iters: u32| {
        let d = target.dim();
        let inits = make_inits(n, d, 77);
        let inv_mass = vec![1.0; d];
        for _ in 0..2 {
            black_box(
                backend
                    .run_chees_soa(target, &inits, steps, l, step_size, &inv_mass, 1234)
                    .unwrap(),
            );
        }
        let t0 = Instant::now();
        let mut acc = 0.0;
        for _ in 0..iters {
            let out = backend
                .run_chees_soa(target, &inits, steps, l, step_size, &inv_mass, 1234)
                .unwrap();
            acc += out.mean_accept;
            black_box(out.chains[0][steps - 1][0]);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(iters);
        println!("{label}: {ms:.3} ms (accept={:.4})", acc / f64::from(iters));
    };

    let gauss10 = GaussTarget::new(10);
    run_backend_case(
        "engine_soa_gauss (n=32,d=10,steps=200,L=4)",
        &gauss10,
        32,
        200,
        4,
        0.15,
        5,
    );

    let ar1 = Ar1Target { d: 50, rho: 0.85 };
    run_backend_case(
        "engine_soa_ar1 (n=64,d=50,steps=100,L=8)",
        &ar1,
        64,
        100,
        8,
        0.08,
        3,
    );

    let gauss32 = GaussTarget::new(32);
    run_backend_case(
        "engine_soa_gauss (n=256,d=32,steps=50,L=4)",
        &gauss32,
        256,
        50,
        4,
        0.15,
        3,
    );

    let logreg = LogRegTarget::synthetic(1000, 20, 99);
    run_backend_case(
        "engine_soa_logreg (N=1000,d=20,n=64,steps=50,L=8)",
        &logreg,
        64,
        50,
        8,
        0.05,
        3,
    );
}
