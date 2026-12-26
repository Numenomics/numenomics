//! Benchmarks and adversarial/parity tests for Win #9 (10WH):
//! BLAS-3 TCE (`metric_adapt`, `polish::TriangularShear`, `stein_zv`) and `state_graph::mbar`.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_lossless,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::suboptimal_flops
)]

use std::hint::black_box;
use std::time::Instant;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_vnext::linalg;
use numenomics_vnext::state_graph::{mbar, mbar_with_gap_tol};
use numenomics_vnext::tce::metric_adapt::LowRankDiagMetric;
use numenomics_vnext::tce::polish::TriangularShear;
use numenomics_vnext::tce::stein_zv::{
    fit_and_apply_zv_split, try_zv_stein_unweighted, try_zv_stein_weighted,
};

/// Generate `n` exact draws and gradients from a zero-mean AR(1) Gaussian with
/// correlation `rho` (`Sigma_{ij} = rho^{|i-j|}`) and exact tridiagonal precision.
fn sample_ar1_gaussian(n: usize, d: usize, rho: f64, seed: u64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, d as u32, 0);
    let mut draws = Vec::with_capacity(n);
    let mut grads = Vec::with_capacity(n);
    let one_m_r2 = 1.0 - rho * rho;
    let sqrt_one_m_r2 = one_m_r2.sqrt();
    let inv_one_m_r2 = 1.0 / one_m_r2;

    for _ in 0..n {
        let mut x = vec![0.0_f64; d];
        x[0] = rng.normal_f64();
        for j in 1..d {
            x[j] = rho * x[j - 1] + sqrt_one_m_r2 * rng.normal_f64();
        }
        // Exact precision of AR(1):
        // (Sigma^{-1} x)_0 = (x_0 - rho * x_1) / (1 - rho^2)
        // (Sigma^{-1} x)_j = ((1 + rho^2) x_j - rho (x_{j-1} + x_{j+1})) / (1 - rho^2)
        // (Sigma^{-1} x)_{d-1} = (x_{d-1} - rho * x_{d-2}) / (1 - rho^2)
        let mut g = vec![0.0_f64; d];
        if d == 1 {
            g[0] = -x[0];
        } else {
            g[0] = -(x[0] - rho * x[1]) * inv_one_m_r2;
            for j in 1..(d - 1) {
                g[j] = -((1.0 + rho * rho) * x[j] - rho * (x[j - 1] + x[j + 1])) * inv_one_m_r2;
            }
            g[d - 1] = -(x[d - 1] - rho * x[d - 2]) * inv_one_m_r2;
        }
        draws.push(x);
        grads.push(g);
    }
    (draws, grads)
}

/// Generate `n` draws and exact scores from an anisotropic `d`-D Gaussian `N(mu, diag(sd^2))`.
fn sample_anisotropic_gaussian(n: usize, d: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut rng = Substream::new(seed, PhaseDomain::Production, d as u32, 1);
    let mu: Vec<f64> = (0..d).map(|j| ((j as f64) * 0.37).sin()).collect();
    let sd: Vec<f64> = (0..d)
        .map(|j| 0.5 + 2.0 * ((j as f64) / (d.max(1) as f64)))
        .collect();
    let mut draws = Vec::with_capacity(n);
    let mut grads = Vec::with_capacity(n);
    for _ in 0..n {
        let mut x = Vec::with_capacity(d);
        let mut g = Vec::with_capacity(d);
        for j in 0..d {
            let z = rng.normal_f64();
            let xj = mu[j] + sd[j] * z;
            x.push(xj);
            g.push(-(xj - mu[j]) / (sd[j] * sd[j]));
        }
        draws.push(x);
        grads.push(g);
    }
    (draws, grads)
}

/// Generate overlapping shifted 1D Gaussians for MBAR: `K` states, `n_total` pooled samples.
fn sample_mbar_ladder(k: usize, n_total: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<usize>) {
    let mut rng = Substream::new(seed, PhaseDomain::Production, k as u32, 2);
    let base = n_total / k;
    let rem = n_total % k;
    let counts: Vec<usize> = (0..k).map(|i| base + usize::from(i < rem)).collect();
    let mut xs = Vec::with_capacity(n_total);
    let mus: Vec<f64> = (0..k).map(|i| 0.3 * (i as f64)).collect();
    let offsets: Vec<f64> = (0..k).map(|i| 0.1 * ((i as f64) * 0.7).sin()).collect();
    for (state, &cnt) in counts.iter().enumerate() {
        for _ in 0..cnt {
            xs.push(mus[state] + rng.normal_f64());
        }
    }
    let mut log_q = Vec::with_capacity(k);
    for j in 0..k {
        let row: Vec<f64> = xs
            .iter()
            .map(|&x| -0.5 * (x - mus[j]).powi(2) + offsets[j])
            .collect();
        log_q.push(row);
    }
    (log_q, counts)
}

/// Reference `O(K^4)` asymptotic covariance from MBAR solution `log_z` (for parity testing).
fn mbar_cov_o4_reference(log_q: &[Vec<f64>], counts: &[usize], log_z: &[f64]) -> Vec<f64> {
    let k = log_q.len();
    let n = log_q[0].len();
    let nk: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
    let ln_nk: Vec<f64> = nk.iter().map(|&c| c.ln()).collect();
    let g: Vec<f64> = log_z.iter().map(|&lz| -lz + log_z[0]).collect();

    let mut wbuf = vec![0.0_f64; n * k];
    for s in 0..n {
        let mut mx = f64::NEG_INFINITY;
        for j in 0..k {
            if counts[j] > 0 {
                mx = mx.max(ln_nk[j] + g[j] + log_q[j][s]);
            }
        }
        let mut sum = 0.0_f64;
        for j in 0..k {
            if counts[j] > 0 {
                sum += (ln_nk[j] + g[j] + log_q[j][s] - mx).exp();
            }
        }
        let den = mx + sum.ln();
        for j in 0..k {
            wbuf[s * k + j] = (g[j] + log_q[j][s] - den).exp();
        }
    }
    let mut wtw = vec![0.0_f64; k * k];
    for s in 0..n {
        for a in 0..k {
            for b in 0..k {
                wtw[a * k + b] += wbuf[s * k + a] * wbuf[s * k + b];
            }
        }
    }
    let (vals, vecs) = linalg::sym_eig(&wtw, k);
    let sig: Vec<f64> = vals.iter().map(|&v| v.max(0.0).sqrt()).collect();
    let mut mm = vec![0.0_f64; k * k];
    for a in 0..k {
        for b in 0..k {
            let vnv: f64 = (0..k)
                .map(|j| vecs[j * k + a] * nk[j] * vecs[j * k + b])
                .sum();
            mm[a * k + b] = if a == b { 1.0 } else { 0.0 } - sig[a] * vnv * sig[b];
        }
    }
    let (m_vals, m_vecs) = linalg::sym_eig(&mm, k);
    let m_mx = m_vals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let m_tol = 64.0 * (k as f64) * f64::EPSILON * m_mx.max(1.0);
    let mp = linalg::eig_rebuild(&m_vals, &m_vecs, k, |l| {
        if l.abs() > m_tol { 1.0 / l } else { 0.0 }
    });
    let mut cov = vec![0.0_f64; k * k];
    for i in 0..k {
        for j in 0..k {
            let mut s = 0.0_f64;
            for a in 0..k {
                for b in 0..k {
                    s += vecs[i * k + a] * sig[a] * mp[a * k + b] * sig[b] * vecs[j * k + b];
                }
            }
            cov[i * k + j] = s;
        }
    }
    let gauge_row: Vec<f64> = (0..k).map(|j| cov[j]).collect();
    let gauge_col: Vec<f64> = (0..k).map(|i| cov[i * k]).collect();
    let c00 = cov[0];
    for i in 0..k {
        for j in 0..k {
            cov[i * k + j] = cov[i * k + j] - gauge_col[i] - gauge_row[j] + c00;
        }
    }
    for i in 0..k {
        if cov[i * k + i] < 0.0 {
            cov[i * k + i] = 0.0;
        }
    }
    cov
}

#[test]
#[ignore = "benchmark: run with --release -- --ignored --nocapture"]
fn bench_win9_tce_and_mbar() {
    println!("\n=== 1. LowRankDiagMetric::from_draws_and_grads (N=2000, AR(1) rho=0.85) ===");
    for &d in &[20_usize, 50, 100, 200] {
        let (draws, grads) = sample_ar1_gaussian(2000, d, 0.85, 0x1000 + d as u64);
        let d_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        let g_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();

        // Warmup + measure max_rank = d
        let _ = black_box(LowRankDiagMetric::from_draws_and_grads(
            &d_refs, &g_refs, None, d,
        ));
        let reps = if d <= 50 { 5 } else { 2 };
        let t0 = Instant::now();
        let mut last_rank = 0;
        for _ in 0..reps {
            let m = LowRankDiagMetric::from_draws_and_grads(
                black_box(&d_refs),
                black_box(&g_refs),
                None,
                d,
            );
            last_rank = m.rank();
            black_box(m);
        }
        let ms_full = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);

        // Warmup + measure max_rank = 16
        let _ = black_box(LowRankDiagMetric::from_draws_and_grads(
            &d_refs, &g_refs, None, 16,
        ));
        let reps16 = if d <= 100 { 5 } else { 3 };
        let t1 = Instant::now();
        let mut last_rank16 = 0;
        for _ in 0..reps16 {
            let m = LowRankDiagMetric::from_draws_and_grads(
                black_box(&d_refs),
                black_box(&g_refs),
                None,
                16,
            );
            last_rank16 = m.rank();
            black_box(m);
        }
        let ms_16 = t1.elapsed().as_secs_f64() * 1e3 / (reps16 as f64);
        println!(
            "metric_adapt D={d:>3} max_rank={d:>3}: {ms_full:>9.3} ms (rank={last_rank}) | max_rank=16: {ms_16:>9.3} ms (rank={last_rank16})"
        );
    }
    // Also D=300, max_rank=16
    {
        let d = 300_usize;
        let (draws, grads) = sample_ar1_gaussian(2000, d, 0.85, 0x1300);
        let d_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        let g_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();
        let _ = black_box(LowRankDiagMetric::from_draws_and_grads(
            &d_refs, &g_refs, None, 16,
        ));
        let t1 = Instant::now();
        let reps = 3;
        let mut last_rank = 0;
        for _ in 0..reps {
            let m = LowRankDiagMetric::from_draws_and_grads(
                black_box(&d_refs),
                black_box(&g_refs),
                None,
                16,
            );
            last_rank = m.rank();
            black_box(m);
        }
        let ms = t1.elapsed().as_secs_f64() * 1e3 / (reps as f64);
        println!("metric_adapt D=300 max_rank= 16: {ms:>9.3} ms (rank={last_rank})");
    }

    println!("\n=== 2. TriangularShear::fit (N=2000, n_eff=2000) ===");
    for &d in &[10_usize, 20, 30, 45, 60] {
        let (draws, _) = sample_ar1_gaussian(2000, d, 0.6, 0x2000 + d as u64);
        let reps = if d <= 20 {
            5
        } else if d <= 30 {
            2
        } else {
            1
        };
        let t0 = Instant::now();
        for _ in 0..reps {
            let s = TriangularShear::fit(black_box(&draws), 2000.0);
            black_box(s);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);
        println!("polish_shear D={d:>3} N=2000: {ms:>9.3} ms");
    }

    println!("\n=== 3. stein_zv::try_zv_stein_weighted (N=4000) ===");
    for &d in &[10_usize, 16, 20, 50, 100, 200] {
        let (draws, grads) = sample_anisotropic_gaussian(4000, d, 0x3000 + d as u64);
        let w = vec![1.0 / 4000.0; 4000];
        let res = try_zv_stein_weighted(&draws, &grads, &w, 4000.0, None, 0.05)
            .expect("ZV Stein should activate");
        let deg = res.diagnostics.degree;
        let nb = res.diagnostics.n_basis;
        let reps = if d <= 20 { 3 } else { 2 };
        let t0 = Instant::now();
        for _ in 0..reps {
            let r = try_zv_stein_weighted(
                black_box(&draws),
                black_box(&grads),
                black_box(&w),
                4000.0,
                None,
                0.05,
            );
            black_box(r);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);
        println!("stein_zv D={d:>3} deg={deg} p={nb:>3} N=4000: {ms:>9.3} ms");
    }

    println!("\n=== 4. state_graph::mbar (E2E) ===");
    for &(k, n_total) in &[
        (25_usize, 5000_usize),
        (50, 10000),
        (80, 12000),
        (100, 10000),
    ] {
        let (log_q, counts) = sample_mbar_ladder(k, n_total, 0x4000 + k as u64);
        let sol = mbar(&log_q, &counts, 0.0).expect("mbar should converge");
        let iters = sol.iterations;
        let reps = if k <= 50 { 3 } else { 2 };
        let t0 = Instant::now();
        for _ in 0..reps {
            let s = mbar(black_box(&log_q), black_box(&counts), 0.0).expect("mbar");
            black_box(s);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / (reps as f64);
        println!("mbar K={k:>3} N={n_total:>5} iters={iters:>2}: {ms:>9.3} ms");
    }
}

#[test]
fn mbar_parity_and_bad_conditions() {
    // 1. Parity against O(K^4) reference across K = 2, 3, 50, 100.
    for &(k, n_total) in &[(2_usize, 200), (3, 300), (50, 2000), (100, 3000)] {
        let (log_q, counts) = sample_mbar_ladder(k, n_total, 0x5000 + k as u64);
        let sol = mbar(&log_q, &counts, 1.25).expect("mbar parity solve");
        let cov_ref = mbar_cov_o4_reference(&log_q, &counts, &sol.log_z);

        let mut max_cov_err = 0.0_f64;
        for idx in 0..(k * k) {
            max_cov_err = max_cov_err.max((sol.cov[idx] - cov_ref[idx]).abs());
        }
        assert!(
            max_cov_err < 1e-12,
            "K={k}: cov parity error {max_cov_err:.3e} >= 1e-12"
        );
        // For K=2, also verify exact agreement with closed-form Bennett (1976) BAR variance:
        // Var(ln Z_1 - ln Z_0) = 1 / (N_0 * N_1 * sum_s W_{s0} W_{s1}) - 1/N_0 - 1/N_1.
        if k == 2 {
            let n0 = counts[0] as f64;
            let n1 = counts[1] as f64;
            let g1 = -sol.log_z[1] + sol.log_z[0];
            let mut cross = 0.0_f64;
            for s in 0..n_total {
                let u0 = n0.ln() + log_q[0][s];
                let u1 = n1.ln() + g1 + log_q[1][s];
                let mx = u0.max(u1);
                let den = mx + ((u0 - mx).exp() + (u1 - mx).exp()).ln();
                let w0 = (log_q[0][s] - den).exp();
                let w1 = (g1 + log_q[1][s] - den).exp();
                cross += w0 * w1;
            }
            let bar_var = 1.0 / (n0 * n1 * cross) - 1.0 / n0 - 1.0 / n1;
            assert!(
                (sol.var_diff(0, 1) - bar_var).abs() < 1e-12,
                "K=2 BAR exact variance mismatch: got {} vs exact {bar_var}",
                sol.var_diff(0, 1)
            );
        }
        // Gauge row/col 0 must be ~0 and covariance must be symmetric & PSD.
        for i in 0..k {
            assert!(
                sol.cov[i].abs() < 1e-12,
                "K={k}: row 0 [{i}]={}",
                sol.cov[i]
            );
            assert!(
                sol.cov[i * k].abs() < 1e-12,
                "K={k}: col 0 [{i}]={}",
                sol.cov[i * k]
            );
            assert!(sol.cov[i * k + i] >= 0.0, "K={k}: neg diag");
            for j in 0..k {
                assert!(
                    (sol.cov[i * k + j] - sol.cov[j * k + i]).abs() < 1e-12,
                    "K={k}: asymmetric cov"
                );
            }
        }
        let (eigs, _) = linalg::sym_eig(&sol.cov, k);
        let min_eig = eigs.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            min_eig > -1e-11,
            "K={k}: cov not PSD, min_eig={min_eig:.3e}"
        );
    }

    // 2. Unsampled intermediate states (N_k = 0).
    {
        let (mut log_q, mut counts) = sample_mbar_ladder(4, 400, 0x5100);
        // State 2 is unsampled: redistribute its samples to state 1 and set counts[2] = 0.
        counts[1] += counts[2];
        counts[2] = 0;
        // Ensure log_q[2] is an intermediate density with finite overlap.
        for s in 0..400 {
            log_q[2][s] = f64::midpoint(log_q[1][s], log_q[3][s]);
        }
        let sol = mbar(&log_q, &counts, 0.0).expect("unsampled intermediate state should succeed");
        assert!(sol.log_z.iter().all(|v| v.is_finite()));
        assert!(sol.cov.iter().all(|v| v.is_finite()));
        let cov_ref = mbar_cov_o4_reference(&log_q, &counts, &sol.log_z);
        let max_err = sol
            .cov
            .iter()
            .zip(&cov_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-12, "unsampled cov parity err={max_err:.3e}");
    }

    // 3. Extreme log-density offsets (+/- 500) must be shift-invariant.
    {
        let (log_q, counts) = sample_mbar_ladder(5, 500, 0x5200);
        let base = mbar(&log_q, &counts, 0.0).expect("base mbar");
        let mut shifted = log_q.clone();
        let shifts = [500.0, -500.0, 250.0, -350.0, 420.0];
        for (j, row) in shifted.iter_mut().enumerate() {
            for v in row.iter_mut() {
                *v += shifts[j];
            }
        }
        let sol = mbar(&shifted, &counts, 0.0).expect("shifted mbar");
        for j in 0..5 {
            let expected = base.log_z[j] + (shifts[j] - shifts[0]);
            assert!(
                (sol.log_z[j] - expected).abs() < 1e-10,
                "shift invariance state {j}: got {} expected {expected}",
                sol.log_z[j]
            );
        }
        for idx in 0..25 {
            assert!(
                (sol.cov[idx] - base.cov[idx]).abs() < 1e-11,
                "shift invariance cov[{idx}]: {} vs {}",
                sol.cov[idx],
                base.cov[idx]
            );
        }
    }

    // 4. Disconnected / near-singular overlap graph must reject cleanly.
    {
        let n = 40;
        let q0 = vec![0.0; n];
        let q1: Vec<f64> = (0..n)
            .map(|i| if i < 20 { -1000.0 } else { 1000.0 })
            .collect();
        let q2: Vec<f64> = (0..n)
            .map(|i| if i < 20 { 1000.0 } else { -1000.0 })
            .collect();
        assert!(mbar(&[q0, q1, q2], &[0, 20, 20], 0.0).is_err());
        assert!(
            mbar_with_gap_tol(
                &[vec![0.0; 4], vec![1e4, 1e4, -1e4, -1e4]],
                &[2, 2],
                0.0,
                1e-6
            )
            .is_err()
        );
    }
}

#[test]
fn metric_adapt_bad_conditions_and_high_d_accuracy() {
    // 1. Constant / zero-variance / collinear draws must not panic or produce NaN/non-SPD.
    {
        let draws = vec![vec![1.0, 2.0, 3.0, 4.0]; 30];
        let grads = vec![vec![0.0, 0.0, 0.0, 0.0]; 30];
        let d_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        let g_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();
        let m = LowRankDiagMetric::from_draws_and_grads(&d_refs, &g_refs, None, 4);
        assert_eq!(m.dim(), 4);
        assert!(m.diag().iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(m.eigvals().iter().all(|v| v.is_finite() && *v > 0.0));
    }

    // 2. Rank-1 collinear draws in 12D.
    {
        let d = 12;
        let n = 200;
        let mut rng = Substream::new(0x6001, PhaseDomain::Pilot, d as u32, 0);
        let mut draws = Vec::with_capacity(n);
        let mut grads = Vec::with_capacity(n);
        for _ in 0..n {
            let z = rng.normal_f64();
            draws.push((0..d).map(|j| ((j + 1) as f64) * z).collect());
            grads.push((0..d).map(|j| -z / ((j + 1) as f64)).collect());
        }
        let d_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        let g_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();
        let m = LowRankDiagMetric::from_draws_and_grads(&d_refs, &g_refs, None, d);
        assert!(m.diag().iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(m.eigvals().iter().all(|v| v.is_finite() && *v > 0.0));
        // SPD check via kinetic energy on random probes.
        for trial in 0..10 {
            let p: Vec<f64> = (0..d)
                .map(|j| (((trial * d + j) as f64) * 1.13).sin())
                .collect();
            let ke = m.kinetic(&p);
            assert!(ke.is_finite() && ke > 0.0, "non-SPD kinetic energy {ke}");
        }
    }

    // 3. High-D (D = 300, max_rank = 16) accuracy and SPD invariants.
    {
        let d = 300;
        let n = 1500;
        let (draws, grads) = sample_ar1_gaussian(n, d, 0.85, 0x6300);
        let d_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
        let g_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();
        let m_lr = LowRankDiagMetric::from_draws_and_grads(&d_refs, &g_refs, None, 16);
        assert!(m_lr.rank() > 0 && m_lr.rank() <= 16);
        assert!(m_lr.eigvals().iter().all(|v| v.is_finite() && *v > 0.0));

        // Verify orthonormal basis.
        for a in 0..m_lr.rank() {
            for b in 0..=a {
                let ip: f64 = m_lr.basis()[a]
                    .iter()
                    .zip(&m_lr.basis()[b])
                    .map(|(x, y)| x * y)
                    .sum();
                let target = if a == b { 1.0 } else { 0.0 };
                assert!(
                    (ip - target).abs() < 1e-11,
                    "D=300 basis not orthonormal at ({a},{b}): {ip}"
                );
            }
        }
        // Verify M^{-1} M = I and whitening round-trip.
        let p: Vec<f64> = (0..d).map(|j| ((j as f64) * 0.29).cos()).collect();
        let mut v = vec![0.0; d];
        m_lr.velocity_into(&p, &mut v);
        let ke = m_lr.kinetic(&p);
        let norm2 = m_lr.mass_norm2(&v);
        assert!(ke > 0.0 && (norm2 - 2.0 * ke).abs() < 1e-9 * (2.0 * ke).max(1.0));
        let w = m_lr.mul_sqrt_inv_mass(&p);
        let rt = m_lr.solve_sqrt_inv_mass(&w);
        for (a, b) in p.iter().zip(&rt) {
            assert!((a - b).abs() < 1e-10);
        }

        // Verify top-4 geometric-mean eigenvalues agree closely with full exact EVD.
        let m_full = LowRankDiagMetric::from_draws_and_grads(&d_refs, &g_refs, None, d);
        let mut eigs_lr = m_lr.eigvals().to_vec();
        let mut eigs_full = m_full.eigvals().to_vec();
        eigs_lr.sort_by(|a, b| b.total_cmp(a));
        eigs_full.sort_by(|a, b| b.total_cmp(a));
        for idx in 0..4.min(eigs_lr.len()).min(eigs_full.len()) {
            let rel = (eigs_lr[idx] - eigs_full[idx]).abs() / eigs_full[idx].max(1.0);
            assert!(
                rel < 0.02,
                "D=300 top eig[{idx}] mismatch: lr={} vs full={} (rel={rel:.3e})",
                eigs_lr[idx],
                eigs_full[idx]
            );
        }
    }
}

#[test]
fn polish_shear_bad_conditions_and_bijection() {
    // 1. Constant / collinear / tiny N draws must handle singular Gram cleanly.
    {
        let const_cloud = vec![vec![2.0, -1.0, 0.5, 3.0]; 50];
        let s = TriangularShear::fit(&const_cloud, 50.0);
        let u = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(s.forward(&u), u);
    }

    // 2. Collinear columns (x_1 = 2 * x_0, x_2 = -x_0): must not produce NaN and must invert exactly.
    {
        let mut rng = Substream::new(0x7001, PhaseDomain::Pilot, 8, 0);
        let cloud: Vec<Vec<f64>> = (0..200)
            .map(|_| {
                let z = rng.normal_f64();
                vec![z, 2.0 * z, -z, z * z - 1.0, 0.5 * z, 0.0]
            })
            .collect();
        let s = TriangularShear::fit(&cloud, 200.0);
        let probe = vec![0.7, -0.4, 1.1, 0.3, -0.8, 0.2];
        let fwd = s.try_forward(&probe).expect("finite forward");
        let inv = s.try_inverse(&fwd).expect("finite inverse");
        for (a, b) in probe.iter().zip(&inv) {
            assert!((a - b).abs() < 1e-12, "bijection failed: {a} vs {b}");
        }
    }

    // 3. Large D (D = 45, exceeding 256 cross-basis cap) must fit cleanly, stay deterministic,
    //    and satisfy exact inverse round-trip.
    {
        let (cloud, _) = sample_ar1_gaussian(600, 45, 0.5, 0x7045);
        let s1 = TriangularShear::fit(&cloud, 600.0);
        let s2 = TriangularShear::fit(&cloud, 600.0);
        let probe: Vec<f64> = (0..45).map(|j| ((j as f64) * 0.21).sin() * 0.5).collect();
        let f1 = s1.try_forward(&probe).expect("finite f1");
        let f2 = s2.try_forward(&probe).expect("finite f2");
        assert_eq!(f1, f2, "TriangularShear::fit must be bitwise deterministic");
        let inv = s1.try_inverse(&f1).expect("finite inv");
        for (a, b) in probe.iter().zip(&inv) {
            assert!((a - b).abs() < 1e-11, "D=45 round-trip error: {a} vs {b}");
        }
    }
}

#[test]
fn stein_zv_bad_conditions_and_zero_leakage() {
    // 1. Tiny N (< 16) returns None cleanly.
    {
        let (draws, grads) = sample_anisotropic_gaussian(10, 3, 0x8001);
        assert!(try_zv_stein_unweighted(&draws, &grads, 10.0, 0.05).is_none());
    }

    // 2. Zero-variance / constant column with valid zero gradient must not NaN.
    {
        let (mut draws, mut grads) = sample_anisotropic_gaussian(400, 4, 0x8002);
        for i in 0..400 {
            draws[i][2] = 5.0;
            grads[i][2] = 0.0;
        }
        // Note: quadratic Stein identity 1 + (x_2 - mu_2) * g_2 = 1 != 0 will properly reject
        // this degenerate constant coordinate in passes_stein_guards (returning None, never NaN).
        let res = try_zv_stein_unweighted(&draws, &grads, 400.0, 0.05);
        assert!(res.is_none());
    }

    // 3. Split-fit zero-leakage invariance: mutating eval draws/grads must not change
    //    diagnostics or cause leakage into pilot plan selection.
    {
        let (fit_x, fit_g) = sample_anisotropic_gaussian(500, 6, 0x8003);
        let (eval_x1, eval_g1) = sample_anisotropic_gaussian(200, 6, 0x8004);
        let (eval_x2, eval_g2) = sample_anisotropic_gaussian(200, 6, 0x8005);
        let fw = vec![1.0 / 500.0; 500];
        let ew = vec![1.0 / 200.0; 200];
        let r1 = fit_and_apply_zv_split(
            &fit_x, &fit_g, &fw, 500.0, &eval_x1, &eval_g1, &ew, 200.0, None, 0.05,
        )
        .expect("split 1");
        let r2 = fit_and_apply_zv_split(
            &fit_x, &fit_g, &fw, 500.0, &eval_x2, &eval_g2, &ew, 200.0, None, 0.05,
        )
        .expect("split 2");
        assert_eq!(
            r1.diagnostics, r2.diagnostics,
            "pilot diagnostics must be strictly independent of eval fold"
        );
    }

    // 4. Deg-1 high-D (D = 60) and deg-2 medium-D (D = 12) both achieve strong variance reduction.
    for &(d, n, min_ratio) in &[(12_usize, 1000_usize, 10.0_f64), (60, 1000, 20.0)] {
        let (draws, grads) = sample_anisotropic_gaussian(n, d, 0x8100 + d as u64);
        let res = try_zv_stein_unweighted(&draws, &grads, n as f64, 0.05)
            .expect("ZV Stein should activate");
        assert_eq!(res.diagnostics.degree, if d <= 20 { 2 } else { 1 });
        assert!(
            res.diagnostics.mean_var_reduction_ratio > min_ratio,
            "D={d}: expected >{min_ratio}x variance reduction, got {}",
            res.diagnostics.mean_var_reduction_ratio
        );
        assert!(res.mean.iter().all(|v| v.is_finite()));
        assert!(res.var.iter().all(|v| v.is_finite() && *v > 0.0));
    }
}

/// FNV-1a 64-bit hash over exact IEEE-754 `f64` bit patterns (for serial vs parallel bit-identity).
fn hash_f64_bits(xs: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        for b in x.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

#[test]
fn polish_shear_serial_parallel_bit_identity_fingerprint() {
    // Runs identically under both default (`parallel`) and `--no-default-features` (serial).
    for &d in &[20_usize, 45] {
        let (cloud, _) = sample_ar1_gaussian(400, d, 0.65, 0x9000 + d as u64);
        let shear = TriangularShear::fit(&cloud, 400.0);
        let probe: Vec<f64> = (0..d).map(|j| ((j as f64) * 0.31).sin() * 0.4).collect();
        let fwd1 = shear.try_forward(&probe).expect("finite fwd");
        let inv1 = shear.try_inverse(&fwd1).expect("finite inv");
        let shear2 = TriangularShear::fit(&cloud, 400.0);
        let fwd2 = shear2.try_forward(&probe).expect("finite fwd2");
        assert_eq!(fwd1, fwd2, "D={d}: repeat fit must be bit-identical");
        for (a, b) in probe.iter().zip(&inv1) {
            assert!((a - b).abs() < 1e-11, "D={d}: inverse error {a} vs {b}");
        }
        eprintln!(
            "SHEAR_BIT_HASH D={d} fwd={:#018x} inv={:#018x}",
            hash_f64_bits(&fwd1),
            hash_f64_bits(&inv1)
        );
    }
}
