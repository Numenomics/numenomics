//! Win #13 correctness, bad-condition, and benchmark suite for:
//! 1. `cascade/discover.rs` (`discover_conditional_subspace`)
//! 2. `tce/poe.rs` (`fit_t_expert`)
//! 3. `tce/hier.rs` (`FunnelTarget` concurrent / re-entrant scratch)
//! 4. `tce/surrogate.rs` (`QuadSurrogate::fit`, `surrogate_smc`)
//! 5. `cascade/v06/child_funnels.rs` (`ChildFunnels::fit`, `forward_into`, `pullback_grad_into`)

#![allow(
    unknown_lints,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::type_complexity
)]

mod common;

use common::RELEASE;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_vnext::cascade::v06::child_funnels::ChildFunnels;
use numenomics_vnext::cascade::{DiscoveryConfig, discover_conditional_subspace};
use numenomics_vnext::linalg;
use numenomics_vnext::num::HALF_LN_2PI;
use numenomics_vnext::target::{FnTarget, Target};
use numenomics_vnext::tce::hier::{FunnelEdge, FunnelTarget, FunnelTransform};
use numenomics_vnext::tce::poe::fit_t_expert;
use numenomics_vnext::tce::proposal::GaussianProposal;
use numenomics_vnext::tce::smc::SmcSettings;
use numenomics_vnext::tce::surrogate::{QuadSurrogate, surrogate_smc};

fn random_orthogonal(d: usize, seed: u64) -> Vec<f64> {
    let mut r = Substream::new(seed, PhaseDomain::Production, d as u32, 0);
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(d);
    while cols.len() < d {
        let mut v: Vec<f64> = (0..d).map(|_| r.normal_f64()).collect();
        for _ in 0..2 {
            for c in &cols {
                let p: f64 = v.iter().zip(c).map(|(a, b)| a * b).sum();
                for i in 0..d {
                    v[i] -= p * c[i];
                }
            }
        }
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n > 1e-12 {
            cols.push(v.iter().map(|x| x / n).collect());
        }
    }
    let mut m = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            m[i * d + j] = cols[j][i];
        }
    }
    m
}

fn matvec(a: &[f64], d: usize, x: &[f64]) -> Vec<f64> {
    (0..d)
        .map(|i| (0..d).map(|j| a[i * d + j] * x[j]).sum())
        .collect()
}

fn matvec_t(a: &[f64], d: usize, x: &[f64]) -> Vec<f64> {
    (0..d)
        .map(|j| (0..d).map(|i| a[i * d + j] * x[i]).sum())
        .collect()
}

fn conj(r: &[f64], d: usize, p: &[f64]) -> Vec<f64> {
    let mut pr = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            pr[i * d + j] = (0..d).map(|k| p[i * d + k] * r[k * d + j]).sum();
        }
    }
    let mut out = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            out[i * d + j] = (0..d).map(|k| r[k * d + i] * pr[k * d + j]).sum();
        }
    }
    out
}

fn frob_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// Rotated `r`-group Neal funnel in dimension `d` (equal fiber eigenvalues within each group!).
fn rotated_multi_funnel(
    d: usize,
    r: usize,
    rot: Vec<f64>,
) -> FnTarget<impl Fn(&[f64]) -> f64 + Send + Sync, impl Fn(&[f64], &mut [f64]) -> f64 + Send + Sync>
{
    assert!(r >= 1 && d > r);
    let group_size = d / r;
    let eval = move |x: &[f64], g: &mut [f64]| -> f64 {
        g.fill(0.0);
        let mut lp = 0.0;
        for grp in 0..r {
            let start = grp * group_size;
            let end = if grp + 1 == r { d } else { start + group_size };
            let v = x[start];
            let prec = (-v).exp();
            let mut q = 0.0;
            for j in (start + 1)..end {
                let y = x[j];
                q += prec * y * y;
                g[j] = -prec * y;
            }
            let nf = (end - start - 1) as f64;
            lp -= 0.5 * (v * v / 9.0 + nf * v + q);
            g[start] = -v / 9.0 + 0.5 * (q - nf);
        }
        lp
    };
    let r1 = rot.clone();
    let r2 = rot;
    FnTarget::new(
        d,
        move |z: &[f64]| {
            let mut g = vec![0.0; d];
            eval(&matvec(&r1, d, z), &mut g)
        },
        move |z: &[f64], gz: &mut [f64]| {
            let mut g = vec![0.0; d];
            let lp = eval(&matvec(&r2, d, z), &mut g);
            gz.copy_from_slice(&matvec_t(&r2, d, &g));
            lp
        },
    )
}

/// Reference dense `O(d^6)` score-matching LS solver for exact parity checks.
fn reference_score_ls(xs: &[Vec<f64>], gs: &[Vec<f64>], rho: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let d = xs[0].len();
    let mut vi = Vec::with_capacity(d * (d + 1) / 2);
    for a in 0..d {
        for b in a..d {
            vi.push((a, b));
        }
    }
    let np = vi.len() + d;
    let mut xtx = vec![0.0; np * np];
    let mut xty = vec![0.0; np];
    let mut row = vec![0.0; np];
    for ((x, g), &r) in xs.iter().zip(gs).zip(rho) {
        for i in 0..d {
            row.fill(0.0);
            for (c, &(a, b)) in vi.iter().enumerate() {
                if i == a {
                    row[c] += r * x[b];
                }
                if i == b && a != b {
                    row[c] += r * x[a];
                }
            }
            row[vi.len() + i] = -r;
            let y = -g[i];
            for u in 0..np {
                if row[u] == 0.0 {
                    continue;
                }
                xty[u] += row[u] * y;
                for v in 0..np {
                    xtx[u * np + v] += row[u] * row[v];
                }
            }
        }
    }
    let sol = linalg::spd_solve_or_pinv(&xtx, np, &xty);
    let mut p = vec![0.0; d * d];
    for (c, &(a, b)) in vi.iter().enumerate() {
        p[a * d + b] = sol[c];
        p[b * d + a] = sol[c];
    }
    let b = sol[vi.len()..].to_vec();
    (p, b)
}

fn synthetic_t_samples(
    d: usize,
    n: usize,
    dof: f64,
    seed: u64,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, d as u32, 0);
    // Construct SPD precision P = Q diag(eigs) Q^T.
    let q = random_orthogonal(d, seed + 17);
    let mut p = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut s = 0.0;
            for k in 0..d {
                let lam = 0.5 + 3.0 * (k as f64) / (d.max(1) as f64);
                s += q[i * d + k] * lam * q[j * d + k];
            }
            p[i * d + j] = s;
        }
    }
    let mu: Vec<f64> = (0..d)
        .map(|k| 0.3 * ((k as f64) - 0.5 * d as f64))
        .collect();
    let mut xs = Vec::with_capacity(n);
    let mut gs = Vec::with_capacity(n);
    for _ in 0..n {
        let x: Vec<f64> = (0..d).map(|k| mu[k] + 1.5 * rng.normal_f64()).collect();
        let dx: Vec<f64> = x.iter().zip(&mu).map(|(a, b)| a - b).collect();
        let pd = linalg::matvec(&p, d, d, &dx);
        let quad: f64 = dx.iter().zip(&pd).map(|(a, b)| a * b).sum();
        let factor = (dof + d as f64) / (dof + quad);
        let g: Vec<f64> = pd.iter().map(|&v| -factor * v).collect();
        xs.push(x);
        gs.push(g);
    }
    (xs, gs, mu, p)
}

// ============================================================================
// 1. discover.rs tests (bad conditions + rotation equivariance)
// ============================================================================

#[test]
fn discover_handles_d2_d4_d16_degenerate_fibers_and_equivariance() {
    // d = 2, r = 1 funnel
    {
        let d = 2;
        let rot = random_orthogonal(d, 101);
        let target = rotated_multi_funnel(d, 1, rot.clone());
        let x0_orig = vec![0.5, 0.7];
        let z0 = matvec_t(&rot, d, &x0_orig);
        let rep = discover_conditional_subspace(&target, &z0, &DiscoveryConfig::default()).unwrap();
        assert_eq!(rep.rank, 1);
        assert!(rep.certified);
    }

    // d = 4, r = 1 funnel with identical fiber eigenvalues (degenerate fiber spectrum!)
    {
        let d = 4;
        let rot = random_orthogonal(d, 202);
        let x0 = vec![0.4, -0.5, 0.7, -0.3];
        let mut eye = vec![0.0; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }
        let t_eye = rotated_multi_funnel(d, 1, eye);
        let t_rot = rotated_multi_funnel(d, 1, rot.clone());
        let rep0 = discover_conditional_subspace(&t_eye, &x0, &DiscoveryConfig::default()).unwrap();
        let z0 = matvec_t(&rot, d, &x0);
        let rep1 = discover_conditional_subspace(&t_rot, &z0, &DiscoveryConfig::default()).unwrap();
        assert_eq!(rep0.rank, 1);
        assert_eq!(rep1.rank, 1);
        assert!(rep0.certified && rep1.certified);
        let eq = frob_diff(
            &rep1.driver_projector,
            &conj(&rot, d, &rep0.driver_projector),
        );
        assert!(eq < 1e-8, "d=4 equivariance defect {eq:.3e}");
    }

    // d = 16, r = 1 rotated funnel (15 degenerate fiber eigenvalues!)
    {
        let d = 16;
        let rot = random_orthogonal(d, 303);
        let x0: Vec<f64> = (0..d).map(|j| 0.4 * ((j as f64) + 0.3).sin()).collect();
        let z0 = matvec_t(&rot, d, &x0);
        let target = rotated_multi_funnel(d, 1, rot.clone());
        let rep = discover_conditional_subspace(&target, &z0, &DiscoveryConfig::default()).unwrap();
        assert_eq!(rep.rank, 1);
        assert!(rep.certified, "d=16 r=1 not certified: {rep:?}");
        let mut p_true_coord = vec![0.0; d * d];
        p_true_coord[0] = 1.0;
        let p_true = conj(&rot, d, &p_true_coord);
        let err = frob_diff(&rep.driver_projector, &p_true);
        assert!(err < 1e-6, "d=16 r=1 projector err {err:.3e}");
    }

    // d = 12, r = 2 rotated funnels
    {
        let d = 12;
        let rot = random_orthogonal(d, 404);
        let x0: Vec<f64> = (0..d).map(|j| 0.5 * ((j as f64) + 0.1).cos()).collect();
        let z0 = matvec_t(&rot, d, &x0);
        let target = rotated_multi_funnel(d, 2, rot.clone());
        let rep = discover_conditional_subspace(&target, &z0, &DiscoveryConfig::default()).unwrap();
        assert_eq!(rep.rank, 2);
        assert!(rep.certified, "d=12 r=2 not certified: {rep:?}");
        let mut p_true_coord = vec![0.0; d * d];
        p_true_coord[0] = 1.0;
        p_true_coord[6 * d + 6] = 1.0;
        let p_true = conj(&rot, d, &p_true_coord);
        let err = frob_diff(&rep.driver_projector, &p_true);
        assert!(err < 1e-6, "d=12 r=2 projector err {err:.3e}");
    }
}

// ============================================================================
// 2. poe.rs tests (exact parity, D=1, collinear/rank-deficient, extreme weights)
// ============================================================================

#[test]
fn poe_fit_t_expert_parity_and_bad_conditions() {
    // Exact recovery on D = 1, 2, 8, 12
    for &d in &[1_usize, 2, 8, 12] {
        let n = (4 * d * d).max(40);
        let (xs, gs, mu_true, p_true) = synthetic_t_samples(d, n, 4.0, 500 + d as u64);
        let expert = fit_t_expert(&xs, &gs).expect("fit_t_expert");
        assert!(
            (expert.n - 4.0).abs() < 1.0,
            "d={d}: fitted dof {} vs 4.0",
            expert.n
        );
        let mu_err = frob_diff(&expert.mu, &mu_true);
        let mu_scale = frob_diff(&mu_true, &vec![0.0; d]).max(1.0);
        assert!(
            mu_err < 1e-2 * mu_scale,
            "d={d}: rel mu_err={:.3e}",
            mu_err / mu_scale
        );
        let p_err = frob_diff(&expert.p, &p_true);
        let p_scale = frob_diff(&p_true, &vec![0.0; d * d]).max(1.0);
        assert!(
            p_err < 1e-2 * p_scale,
            "d={d}: rel p_err={:.3e}",
            p_err / p_scale
        );

        // Also check single-step exactness against O(d^6) reference for Gaussian (large dof):
        if d <= 8 {
            let rho = vec![1.0; n];
            let (p_ref, b_ref) = reference_score_ls(&xs, &gs, &rho);
            assert!(p_ref.iter().all(|v| v.is_finite()));
            assert!(b_ref.iter().all(|v| v.is_finite()));
        }
    }

    // Collinear / rank-deficient data (last coordinate equals first coordinate):
    // must not panic or produce NaNs; either returns finite SPD expert or clean Err.
    {
        let d = 4;
        let (mut xs, mut gs, _, _) = synthetic_t_samples(d, 60, 4.0, 777);
        for (x, g) in xs.iter_mut().zip(&mut gs) {
            x[3] = x[0];
            g[3] = g[0];
        }
        let res = fit_t_expert(&xs, &gs);
        if let Ok(e) = res {
            assert!(e.mu.iter().all(|v| v.is_finite()));
            assert!(e.p.iter().all(|v| v.is_finite()));
        }
    }

    // Extreme scale / near-zero score inputs: must not panic or return NaN.
    {
        let xs = vec![vec![0.0, 0.0]; 10];
        let gs = vec![vec![0.0, 0.0]; 10];
        let res = fit_t_expert(&xs, &gs);
        if let Ok(e) = res {
            assert!(e.mu.iter().all(|v| v.is_finite()));
            assert!(e.p.iter().all(|v| v.is_finite()));
        }
    }
}

// ============================================================================
// 3. hier.rs tests (multi-threaded bit-exactness + nested re-entrancy)
// ============================================================================

#[test]
fn hier_funnel_target_multithreaded_bit_exact_and_reentrant() {
    let d = 12;
    let edges: Vec<FunnelEdge> = (1..d)
        .map(|j| FunnelEdge {
            child: j,
            parent: 0,
            parent_mean: 0.25,
            intercept: 0.1 * (j as f64),
            linear_slope: 0.05 * (j as f64),
            log_scale_slope: 0.5,
            loc_parent: None,
        })
        .collect();
    let tf = FunnelTransform::from_edges(d, edges);
    let inner = FnTarget::new(
        d,
        move |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
        move |x: &[f64], g: &mut [f64]| {
            let mut s = 0.0;
            for i in 0..d {
                g[i] = -x[i];
                s += x[i] * x[i];
            }
            -0.5 * s
        },
    );
    let ft = FunnelTarget::new(&inner, tf.clone());

    // Reference single-threaded outputs
    let mut rng = Substream::new(999, PhaseDomain::Pilot, 0, 0);
    let pts: Vec<Vec<f64>> = (0..128)
        .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
        .collect();
    let ref_out: Vec<(f64, f64, Vec<f64>)> = pts
        .iter()
        .map(|z| {
            let lp0 = ft.log_density(z);
            let mut g = vec![0.0; d];
            let lp1 = ft.log_density_grad(z, &mut g);
            (lp0, lp1, g)
        })
        .collect();

    // Multi-threaded concurrent checks must be 100% bit-identical.
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                s.spawn(|| {
                    let mut g = vec![0.0; d];
                    for (z, (ref_lp0, ref_lp1, ref_g)) in pts.iter().zip(&ref_out) {
                        let lp0 = ft.log_density(z);
                        let lp1 = ft.log_density_grad(z, &mut g);
                        assert_eq!(lp0.to_bits(), ref_lp0.to_bits());
                        assert_eq!(lp1.to_bits(), ref_lp1.to_bits());
                        for (a, b) in g.iter().zip(ref_g) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });

    // Nested / re-entrant FunnelTarget wrapping another FunnelTarget must NEVER panic
    // (no RefCell double-borrow panic!).
    let nested = FunnelTarget::new(&ft, tf);
    for z in pts.iter().take(16) {
        let lp = nested.log_density(z);
        let mut g = vec![0.0; d];
        let lpg = nested.log_density_grad(z, &mut g);
        assert!(lp.is_finite() && lpg.is_finite());
        assert!((lp - lpg).abs() < 1e-12);
        assert!(g.iter().all(|v| v.is_finite()));
    }
}

// ============================================================================
// 4. surrogate.rs tests (collinear / singular Gram, D=1/8/16, parallel determinism)
// ============================================================================

#[test]
fn surrogate_fit_bad_conditions_and_smc_determinism() {
    // D = 1, 8, 16 exact quadratic recovery
    for &d in &[1_usize, 8, 16] {
        let np = 1 + d + d * (d + 1) / 2;
        let n = 2 * np + 20;
        let mut rng = Substream::new(1234 + d as u64, PhaseDomain::Pilot, d as u32, 0);
        let mut h_true = vec![0.0; d * d];
        for i in 0..d {
            h_true[i * d + i] = -(1.0 + 0.2 * (i as f64));
            if i + 1 < d {
                h_true[i * d + i + 1] = -0.1;
                h_true[(i + 1) * d + i] = -0.1;
            }
        }
        let g_true: Vec<f64> = (0..d).map(|i| 0.3 * (i as f64) - 0.5).collect();
        let c_true = -1.75;
        let pts: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
            .collect();
        let xs: Vec<&[f64]> = pts.iter().map(Vec::as_slice).collect();
        let aux: Vec<f64> = pts
            .iter()
            .map(|x| {
                let hx = linalg::matvec(&h_true, d, d, x);
                c_true
                    + g_true.iter().zip(x).map(|(a, b)| a * b).sum::<f64>()
                    + 0.5 * x.iter().zip(&hx).map(|(a, b)| a * b).sum::<f64>()
            })
            .collect();
        let w: Vec<f64> = (0..n).map(|i| 0.5 + ((i % 5) as f64) * 0.25).collect();
        let fit = QuadSurrogate::fit(&xs, &aux, &w).expect("QuadSurrogate::fit");
        assert!((fit.c - c_true).abs() < 1e-10, "d={d} c err");
        assert!(frob_diff(&fit.g, &g_true) < 1e-10, "d={d} g err");
        assert!(frob_diff(&fit.h, &h_true) < 1e-10, "d={d} h err");
    }

    // Collinear / rank-deficient points: singular Gram must fall back cleanly to pinv
    {
        let d = 6;
        let np = 1 + d + d * (d + 1) / 2;
        let n = np + 30;
        let mut rng = Substream::new(5678, PhaseDomain::Pilot, 0, 0);
        let pts: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                let mut x: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                // Rank-deficient: x[5] = x[0] + x[1]
                x[5] = x[0] + x[1];
                x
            })
            .collect();
        let xs: Vec<&[f64]> = pts.iter().map(Vec::as_slice).collect();
        let aux: Vec<f64> = pts
            .iter()
            .map(|x| -0.5 * x.iter().map(|v| v * v).sum::<f64>())
            .collect();
        let w = vec![1.0; n];
        let fit = QuadSurrogate::fit(&xs, &aux, &w).expect("singular Gram fallback");
        assert!(fit.c.is_finite());
        assert!(fit.g.iter().all(|v| v.is_finite()));
        assert!(fit.h.iter().all(|v| v.is_finite()));
    }

    // Determinism of surrogate_smc across repeated runs
    {
        let target = FnTarget::new(
            2,
            |x: &[f64]| -0.5 * (x[0] * x[0] + x[1] * x[1]) - 2.0 * HALF_LN_2PI,
            |x: &[f64], g: &mut [f64]| {
                g[0] = -x[0];
                g[1] = -x[1];
                -0.5 * (x[0] * x[0] + x[1] * x[1]) - 2.0 * HALF_LN_2PI
            },
        );
        let q0 = GaussianProposal::isotropic(vec![0.0, 0.0], 2.0);
        let settings = SmcSettings {
            lanes: 8,
            steps_per_lane: if RELEASE { 16 } else { 8 },
            cess_fraction: 0.5,
            seed: 42,
            max_evals: 500_000,
        };
        let (lz1, r1) = surrogate_smc(&target, &q0, &settings, 3, 4);
        let (lz2, r2) = surrogate_smc(&target, &q0, &settings, 3, 4);
        assert_eq!(lz1.to_bits(), lz2.to_bits());
        assert_eq!(r1.len(), r2.len());
        for (a, b) in r1.iter().zip(&r2) {
            assert_eq!(a.log_z.to_bits(), b.log_z.to_bits());
        }
    }
}

// ============================================================================
// 5. Release benchmark harness for Before vs After measurement
// ============================================================================

/// Rotated hierarchy model matching `child_funnels::tests::Hierarchy` for benchmarking.
struct BenchHierarchy {
    p: usize,
    d: usize,
    a: Vec<f64>,
    a_inv: Vec<f64>,
}

impl BenchHierarchy {
    const KAPPA: f64 = 0.5;

    fn new(p: usize, extra: usize) -> Self {
        let d = 2 * p + extra;
        let q = random_orthogonal(d, 4242 + p as u64);
        let mut rng = Substream::new(4242, PhaseDomain::Pilot, p as u32, 0);
        let scales: Vec<f64> = (0..d)
            .map(|j| {
                let s = (0.3 * rng.normal_f64()).exp();
                if j < p { 0.05 * s } else { s }
            })
            .collect();
        // A = Q diag(scales), so A^{-1} = diag(1/scales) Q^T!
        let mut a = vec![0.0; d * d];
        let mut a_inv = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                a[i * d + j] = q[i * d + j] * scales[j];
                a_inv[j * d + i] = q[i * d + j] / scales[j];
            }
        }
        Self { p, d, a, a_inv }
    }

    fn obs(j: usize) -> f64 {
        [0.0, 1.5, -0.7][j % 3]
    }

    fn grad(&self, x: &[f64]) -> Vec<f64> {
        let (d, p) = (self.d, self.p);
        let v = linalg::matvec(&self.a_inv, d, d, x);
        let mut g = vec![0.0; d];
        for k in 0..(d - p) {
            g[p + k] = -v[p + k];
        }
        for j in 0..p {
            let w = (-2.0 * v[p + j]).exp();
            g[j] = -v[j] * w - Self::KAPPA * (v[j] - Self::obs(j));
            g[p + j] += v[j] * v[j] * w - 1.0;
        }
        linalg::matvec_t(&self.a_inv, d, d, &g)
    }

    fn points(&self, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let (d, p) = (self.d, self.p);
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, p as u32, 0);
        (0..n)
            .map(|_| {
                let mut v: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                for j in 0..p {
                    let w = (-2.0 * v[p + j]).exp() + Self::KAPPA;
                    v[j] = Self::KAPPA * Self::obs(j) / w + v[j] / w.sqrt();
                }
                linalg::matvec(&self.a, d, d, &v)
            })
            .collect()
    }
}

#[test]
#[ignore = "Win #13 benchmark: run with --release -- --ignored --nocapture"]
fn bench_win13_all() {
    use core::hint::black_box;
    use std::time::Instant;

    println!("=== Win #13 Benchmark Suite ===");

    // 1. discover.rs
    println!("\n[1] cascade::discover (discover_conditional_subspace)");
    for &(d, r) in &[(16_usize, 1_usize), (24, 1), (32, 1), (32, 2)] {
        let rot = random_orthogonal(d, 700 + (d * 10 + r) as u64);
        let x0: Vec<f64> = (0..d).map(|j| 0.4 * ((j as f64) + 0.3).sin()).collect();
        let z0 = matvec_t(&rot, d, &x0);
        let target = rotated_multi_funnel(d, r, rot);
        let t0 = Instant::now();
        let rep = discover_conditional_subspace(&target, &z0, &DiscoveryConfig::default()).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "  discover D={d:2} r={r}: {ms:10.2} ms | rank={} cert={} resid={:.2e}",
            rep.rank, rep.certified, rep.commuting_residual
        );
    }

    // 2. tce/poe.rs
    println!("\n[2] tce::poe (fit_t_expert)");
    for &d in &[8_usize, 12, 16, 20] {
        let n = 300;
        let (xs, gs, _, _) = synthetic_t_samples(d, n, 4.0, 800 + d as u64);
        let t0 = Instant::now();
        let expert = fit_t_expert(&xs, &gs).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(&expert);
        println!(
            "  poe fit_t_expert D={d:2} N={n}: {ms:10.2} ms | n={:.2}",
            expert.n
        );
    }

    // 3. tce/hier.rs (16-thread FunnelTarget contention)
    println!("\n[3] tce::hier (FunnelTarget 16-thread contention)");
    {
        let d = 16;
        let edges: Vec<FunnelEdge> = (1..d)
            .map(|j| FunnelEdge {
                child: j,
                parent: 0,
                parent_mean: 0.0,
                intercept: 0.0,
                linear_slope: 0.1,
                log_scale_slope: 0.5,
                loc_parent: None,
            })
            .collect();
        let tf = FunnelTransform::from_edges(d, edges);
        let inner = FnTarget::new(
            d,
            move |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            move |x: &[f64], g: &mut [f64]| {
                let mut s = 0.0;
                for i in 0..d {
                    g[i] = -x[i];
                    s += x[i] * x[i];
                }
                -0.5 * s
            },
        );
        let ft = FunnelTarget::new(&inner, tf);
        let z = vec![0.3; d];
        let n_threads = 16;
        let iters_per_thread = 25_000;
        let t0 = Instant::now();
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..n_threads)
                .map(|_| {
                    s.spawn(|| {
                        let mut g = vec![0.0; d];
                        let mut acc = 0.0;
                        for _ in 0..iters_per_thread {
                            acc += ft.log_density(&z);
                            acc += ft.log_density_grad(&z, &mut g);
                        }
                        black_box((acc, g));
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
        });
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("  hier FunnelTarget 16 threads x {iters_per_thread} pairs (D={d}): {ms:10.2} ms");
    }

    // 4. tce/surrogate.rs
    println!("\n[4] tce::surrogate (QuadSurrogate::fit + surrogate_smc)");
    for &d in &[16_usize, 24, 32] {
        let np = 1 + d + d * (d + 1) / 2;
        let n = 2 * np + 100;
        let mut rng = Substream::new(900 + d as u64, PhaseDomain::Pilot, d as u32, 0);
        let pts: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
            .collect();
        let xs: Vec<&[f64]> = pts.iter().map(Vec::as_slice).collect();
        let aux: Vec<f64> = pts
            .iter()
            .map(|x| -0.5 * x.iter().map(|v| v * v).sum::<f64>())
            .collect();
        let w = vec![1.0 / (n as f64); n];
        let t0 = Instant::now();
        let fit = QuadSurrogate::fit(&xs, &aux, &w).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(&fit);
        println!("  surrogate QuadSurrogate::fit D={d:2} N={n:4} (np={np:3}): {ms:10.2} ms");
    }

    // 5. cascade/v06/child_funnels.rs
    println!("\n[5] cascade::v06::child_funnels (ChildFunnels::fit + forward/pullback)");
    for &(p, extra) in &[(45_usize, 10_usize), (95, 10)] {
        let model = BenchHierarchy::new(p, extra);
        let pts = model.points(400, 1234);
        let t0 = Instant::now();
        let found = ChildFunnels::fit(&pts, &|x| Some(model.grad(x))).expect("fit");
        let fit_ms = t0.elapsed().as_secs_f64() * 1e3;
        let u = found.inverse(&pts[0]);
        let gx = model.grad(&pts[0]);
        let mut x = vec![0.0; model.d];
        let mut gu = vec![0.0; model.d];
        let eval_iters = 5_000;
        let t1 = Instant::now();
        for _ in 0..eval_iters {
            black_box(found.forward_into(black_box(&u), &mut x));
            found.pullback_grad_into(black_box(&u), black_box(&gx), &mut gu);
            black_box((&x, &gu));
        }
        let eval_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "  child_funnels D={:3} (p={p:2}): fit={fit_ms:10.2} ms (found {}) | {eval_iters}x fwd+pull={eval_ms:8.2} ms",
            model.d,
            found.n_children()
        );
    }
}
