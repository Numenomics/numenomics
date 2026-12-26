#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use std::time::Instant;

use faer::Mat;
use numenomics_algo::aegis_abi::{energy_distance_point, godambe_sandwich_eta, lyddon_fisher_eta};
use numenomics_algo::cascade_pde::{CascadePdeSolver, CascadePdeSpec, PdeKind, PdeParams, expm};
use numenomics_algo::cascade_pdmp::{
    SparseLogisticSubsampleOracle, StickyZigZagConfig, run_sticky_zigzag,
};
use numenomics_core::rng::{PhaseDomain, Substream};

fn make_fp_spec(d: usize) -> CascadePdeSpec {
    let mut a = vec![0.0; d * d];
    let mut sigma = vec![0.0; d * d];
    let mut mu = vec![0.0; d];
    for i in 0..d {
        a[i * d + i] = 1.2 + 0.01 * (i as f64);
        if i + 1 < d {
            a[i * d + (i + 1)] = 0.25;
            a[(i + 1) * d + i] = -0.15;
        }
        sigma[i * d + i] = 0.8;
        if i + 1 < d {
            sigma[i * d + (i + 1)] = 0.1;
            sigma[(i + 1) * d + i] = 0.1;
        }
        mu[i] = 0.1 * ((i % 5) as f64 - 2.0);
    }
    CascadePdeSpec {
        kind: PdeKind::FokkerPlanck,
        dim: d,
        domain_lo: vec![-2.0; d],
        domain_hi: vec![2.0; d],
        t_horizon: 1.0,
        boundary_time: 0.0,
        params: PdeParams {
            a,
            sigma,
            mu,
            ..Default::default()
        },
        seed: 42,
        n_qmc: 256,
    }
}

type LogisticProblem = (usize, Vec<Vec<(usize, f64)>>, Vec<f64>, Vec<f64>);

fn build_logistic_highd_problem() -> LogisticProblem {
    let d = 965_usize;
    let n_obs = 48_250_usize;
    let n_cont = 15_usize;
    let n_cat = d - n_cont;

    let mut beta_true = vec![0.0_f64; d];
    for &(col, val) in &[(0, 1.5), (1, -1.6), (2, 1.4), (3, -1.3), (4, 1.7)] {
        beta_true[col] = val;
    }
    for &(col, val) in &[
        (n_cont, 2.4),
        (n_cont + 1, -2.5),
        (n_cont + 2, 2.3),
        (n_cont + 3, -2.4),
        (n_cont + 4, 2.6),
    ] {
        beta_true[col] = val;
    }

    let mut rng = Substream::new(2026_4301, PhaseDomain::Pilot, 0, 0);
    let mut rows = Vec::with_capacity(n_obs);
    let mut labels = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        let mut row = Vec::with_capacity(n_cont + 1);
        let mut eta = 0.0_f64;
        for c in 0..n_cont {
            let x_ic = rng.normal_f64() * 0.5;
            row.push((c, x_ic));
            eta += x_ic * beta_true[c];
        }
        let cat_col = n_cont + (i % n_cat);
        row.push((cat_col, 1.0));
        eta += beta_true[cat_col];
        let p = 1.0 / (1.0 + (-eta).exp());
        let y = if rng.uniform_f64() < p { 1.0 } else { 0.0 };
        rows.push(row);
        labels.push(y);
    }
    (d, rows, labels, beta_true)
}

#[test]
#[ignore = "Release benchmark harness (run explicitly with --release -- --ignored --nocapture)"]
fn bench_win16_all() {
    let mut rng = Substream::new(12345, PhaseDomain::Pilot, 0, 0);

    println!("\n=== 1a. energy_distance_point (D=16) ===");
    let d_ed = 16_usize;
    for &n_ref in &[256_usize, 512, 1024, 2048] {
        let mut y_ref = vec![0.0_f64; n_ref * d_ed];
        rng.fill_normal_f64(&mut y_ref);
        let mut y_obs = vec![0.0_f64; d_ed];
        rng.fill_normal_f64(&mut y_obs);
        // Warmup
        let val = energy_distance_point(&y_ref, n_ref, d_ed, &y_obs).unwrap();
        let iters = if n_ref <= 512 { 3 } else { 1 };
        let t0 = Instant::now();
        let mut acc = 0.0;
        for _ in 0..iters {
            acc += energy_distance_point(&y_ref, n_ref, d_ed, &y_obs).unwrap();
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(iters);
        println!(
            "energy_distance_point n_ref={n_ref:>4} D={d_ed}: {ms:>10.3} ms  (val={val:.15e}, sum={acc:.6e})"
        );
    }

    println!("\n=== 1b. godambe_sandwich_eta & lyddon_fisher_eta (N=5000) ===");
    let n_obs = 5000_usize;
    for &dim in &[64_usize, 128] {
        let mut g = vec![0.0_f64; n_obs * dim];
        rng.fill_normal_f64(&mut g);
        let mut h = vec![0.0_f64; dim * dim];
        for r in 0..dim {
            h[r * dim + r] = (n_obs as f64) * 1.5;
            if r + 1 < dim {
                h[r * dim + (r + 1)] = (n_obs as f64) * 0.1;
                h[(r + 1) * dim + r] = (n_obs as f64) * 0.1;
            }
        }
        let iters = if dim == 64 { 5 } else { 3 };
        let t0 = Instant::now();
        let mut eg = 0.0;
        for _ in 0..iters {
            eg = godambe_sandwich_eta(&g, n_obs, &h, dim, 0.01, 1e-4).unwrap();
        }
        let ms_g = t0.elapsed().as_secs_f64() * 1e3 / f64::from(iters);

        let t1 = Instant::now();
        let mut el = 0.0;
        for _ in 0..iters {
            el = lyddon_fisher_eta(&g, n_obs, &h, dim, 0.01, 1e-4).unwrap();
        }
        let ms_l = t1.elapsed().as_secs_f64() * 1e3 / f64::from(iters);
        println!(
            "godambe N={n_obs} D={dim:>3}: {ms_g:>8.3} ms (eta={eg:.12}) | lyddon: {ms_l:>8.3} ms (eta={el:.12})"
        );
    }

    println!("\n=== 2. cascade_pde expm & FokkerPlanck (10 timestamps) ===");
    for &n in &[64_usize, 128] {
        let a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                -0.8
            } else if i + 1 == j {
                0.2
            } else if j + 1 == i {
                -0.15
            } else {
                0.01 / ((i as f64 - j as f64).abs() + 1.0)
            }
        });
        let iters = if n == 64 { 5 } else { 2 };
        let t0 = Instant::now();
        let mut tr = 0.0;
        for _ in 0..iters {
            let e = expm(&a);
            tr = (0..n).map(|i| e[(i, i)]).sum::<f64>();
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(iters);
        println!("expm({n:>3}x{n:>3}): {ms:>9.3} ms (trace={tr:.12})");
    }

    for &d in &[32_usize, 64] {
        let spec = make_fp_spec(d);
        let t0 = Instant::now();
        let mut solver = CascadePdeSolver::fit(spec, |x: &[f64]| {
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        })
        .unwrap();
        let ts: Vec<f64> = (1..=10).map(|k| 0.1 * f64::from(k)).collect();
        let xs = vec![0.1_f64; ts.len() * d];
        let vals = solver.evaluate_batch(&xs, &ts);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "CascadePdeSolver FokkerPlanck d={d:>2} (10 ts): {ms:>9.3} ms (v0={:.10}, v9={:.10})",
            vals[0], vals[9]
        );
    }

    println!("\n=== 3. SparseLogisticSubsampleOracle d=965, N=48250 (fit_map_reference) ===");
    let (d, rows, labels, beta_true) = build_logistic_highd_problem();
    let t0 = Instant::now();
    let mut oracle = SparseLogisticSubsampleOracle::new(d, &rows, &labels, 2.0, 0.01);
    oracle.fit_map_reference(15);
    let t_setup = t0.elapsed().as_secs_f64() * 1e3;
    let cfg = StickyZigZagConfig {
        total_time: 80.0,
        burnin_time: 20.0,
        max_events: 100_000_000,
        seed: 2026_4399,
        chain_id: 0,
        n_snapshots: 0,
        init_x: None,
        init_sign: None,
    };
    let t1 = Instant::now();
    let res = run_sticky_zigzag(&oracle, &cfg);
    let t_run = t1.elapsed().as_secs_f64() * 1e3;
    let mut tp = 0_usize;
    let mut fp = 0_usize;
    let mut fn_cnt = 0_usize;
    for j in 0..d {
        match (beta_true[j] != 0.0, res.inclusion_probs[j] > 0.5) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (true, false) => fn_cnt += 1,
            (false, false) => {}
        }
    }
    let f1 = (2 * tp) as f64 / (2 * tp + fp + fn_cnt).max(1) as f64;
    println!(
        "logistic(fit_map_reference): setup={t_setup:.1} ms, run={t_run:.1} ms, total={:.1} ms, events={}, refl={}, thin_rej={}, viol={}, F1={f1:.4}",
        t_setup + t_run,
        res.n_events,
        res.n_reflections,
        res.n_thin_rejects,
        res.n_bound_violations
    );
}

const RELEASE: bool = !cfg!(debug_assertions);

#[test]
fn energy_distance_catastrophic_cancellation_extreme_exponents_and_determinism() {
    // 1. Catastrophic cancellation: obs = [0, 1e-6], ref = [[-1e7, 0], [1e7, 0]].
    // Exact E_dist = 2 * (sqrt(1e14 + 1e-12) - 1e7) = 2 * 1e-12 / (sqrt(1e14 + 1e-12) + 1e7) = 1e-19.
    let ed_cancel = energy_distance_point(&[-1e7, 0.0, 1e7, 0.0], 2, 2, &[0.0, 1e-6])
        .expect("catastrophic cancellation");
    let expected_cancel = 1e-19_f64;
    let rel_cancel = (ed_cancel - expected_cancel).abs() / expected_cancel;
    assert!(
        rel_cancel < 1e-15,
        "cancellation fallback failed: got {ed_cancel:.17e}, expected {expected_cancel:.17e}, rel={rel_cancel:e}"
    );

    // 2. Points differing at 1e-13 around 1e8 with unit baseline cancellation.
    // d(obs, r0) = 1e-13, d(obs, r1) = sqrt(1 + 1e-26) = 1 + 0.5e-26, d(r0, r1) = 1.0
    // => exact E_dist = 1e-13 + 0.5e-26.
    let ed_1e8 = energy_distance_point(&[1e8, 1e-13, 1e8 + 1.0, 1e-13], 2, 2, &[1e8, 0.0])
        .expect("1e8 cancellation");
    let expected_1e8 = 1e-13_f64 + 0.5e-26_f64;
    let rel_1e8 = (ed_1e8 - expected_1e8).abs() / expected_1e8;
    assert!(
        rel_1e8 < 1e-15,
        "1e8 + 1e-13 fallback failed: got {ed_1e8:.17e}, expected {expected_1e8:.17e}, rel={rel_1e8:e}"
    );

    // 3. Direct 1e-13 offset around 1e8 (zero pairwise spread).
    let ed_1e8_zero_spread =
        energy_distance_point(&[1e8, 0.0, 1e8, 0.0], 2, 2, &[1e8, 1e-13]).expect("1e8 offset");
    assert!(
        (ed_1e8_zero_spread - 2e-13).abs() / 2e-13 < 1e-15,
        "got {ed_1e8_zero_spread:.17e}"
    );

    // 4. Tiny (1e-200) and huge (1e200) scales: automatic Shewchuk fallback with < 1e-15 parity.
    for &scale in &[1e-200_f64, 1e200_f64] {
        // Right triangle 3-4-5 scaled: obs=(0, 3s), ref=[(0,0), (4s,0)].
        // E_dist = (3s + 5s) - 4s = 4s.
        let y_ref = [0.0, 0.0, 4.0 * scale, 0.0];
        let y_obs = [0.0, 3.0 * scale];
        let ed = energy_distance_point(&y_ref, 2, 2, &y_obs).expect("extreme scale");
        let expected = 4.0 * scale;
        let rel = (ed - expected).abs() / expected;
        assert!(
            rel < 1e-15,
            "scale={scale:e}: got {ed:.17e}, expected {expected:.17e}, rel={rel:e}"
        );
    }

    // 5. Subnormal values.
    let sub = f64::from_bits(16);
    let ed_sub = energy_distance_point(&[sub, 2.0 * sub], 2, 1, &[0.0]).expect("subnormal");
    assert_eq!(ed_sub, 2.0 * sub);

    // 6. Identical points (zero and non-zero) -> exact 0.0.
    assert_eq!(
        energy_distance_point(&[0.0; 12], 4, 3, &[0.0; 3]).unwrap(),
        0.0
    );
    let pt = [1.234_567_89, -9.876_543_21, 42.0];
    let mut rep = Vec::new();
    for _ in 0..8 {
        rep.extend_from_slice(&pt);
    }
    assert_eq!(energy_distance_point(&rep, 8, 3, &pt).unwrap(), 0.0);

    // 7. Edge sizes: n_ref = 1 errors; n_ref = 2 works across D = 1, 2, 7, 16.
    assert!(energy_distance_point(&[1.0, 2.0], 1, 2, &[1.0, 2.0]).is_err());
    for &d in &[1_usize, 2, 7, 16] {
        let mut r = vec![0.0; 2 * d];
        for k in 0..d {
            r[d + k] = 1.0;
        }
        let obs = vec![2.0; d];
        let ed = energy_distance_point(&r, 2, d, &obs).unwrap();
        // d(obs, r0) = 2*sqrt(d), d(obs, r1) = sqrt(d), d(r0, r1) = sqrt(d) => E_dist = 2*sqrt(d).
        let expected = 2.0 * (d as f64).sqrt();
        assert!(
            (ed - expected).abs() / expected < 1e-14,
            "d={d}: got {ed}, expected {expected}"
        );
    }

    // 8. Determinism and serial-vs-parallel bit-identity above parallel threshold (n_ref = 96 >= 64).
    let mut rng = Substream::new(0x5EED_ED01, PhaseDomain::Pilot, 0, 0);
    let n_ref = 96_usize;
    let d = 16_usize;
    let mut y_ref = vec![0.0; n_ref * d];
    rng.fill_normal_f64(&mut y_ref);
    let mut y_obs = vec![0.0; d];
    rng.fill_normal_f64(&mut y_obs);
    let ed1 = energy_distance_point(&y_ref, n_ref, d, &y_obs).unwrap();
    let ed2 = energy_distance_point(&y_ref, n_ref, d, &y_obs).unwrap();
    assert_eq!(ed1.to_bits(), ed2.to_bits(), "must be bit-deterministic");

    // Verify fast path matches direct high-precision f64 reference within 1e-14.
    let mut s_obs = 0.0_f64;
    for i in 0..n_ref {
        let ri = &y_ref[i * d..(i + 1) * d];
        s_obs += y_obs
            .iter()
            .zip(ri.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
    }
    let mut s_ref = 0.0_f64;
    for i in 0..n_ref {
        let ri = &y_ref[i * d..(i + 1) * d];
        for j in (i + 1)..n_ref {
            let rj = &y_ref[j * d..(j + 1) * d];
            s_ref += ri
                .iter()
                .zip(rj.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
        }
    }
    let ref_ed =
        (2.0 * s_obs / (n_ref as f64) - 2.0 * s_ref / ((n_ref * (n_ref - 1)) as f64)).max(0.0);
    assert!(
        (ed1 - ref_ed).abs() / ref_ed < 1e-14,
        "fast path {ed1:.17e} vs ref {ref_ed:.17e}"
    );
}

/// Scalar reference implementation of `godambe_sandwich_eta` and `lyddon_fisher_eta` for parity checks.
fn scalar_ref_godambe_lyddon(
    g: &[f64],
    n_obs: usize,
    h: &[f64],
    dim: usize,
    eta_min: f64,
    ridge: f64,
) -> (f64, f64) {
    let mut j = vec![0.0; dim * dim];
    for i in 0..n_obs {
        let gi = &g[i * dim..(i + 1) * dim];
        for r in 0..dim {
            for c in 0..dim {
                j[r * dim + c] += gi[r] * gi[c];
            }
        }
    }
    let chol = |a: &[f64]| -> Option<Vec<f64>> {
        let mut jitter = 0.0;
        for attempt in 0..10 {
            let mut l = vec![0.0; dim * dim];
            let mut ok = true;
            for r in 0..dim {
                for c in 0..=r {
                    let mut s = a[r * dim + c] + if r == c { jitter } else { 0.0 };
                    for k in 0..c {
                        s -= l[r * dim + k] * l[c * dim + k];
                    }
                    if r == c {
                        if !(s > 0.0 && s.is_finite()) {
                            ok = false;
                            break;
                        }
                        l[r * dim + r] = s.sqrt();
                    } else {
                        l[r * dim + c] = s / l[c * dim + c];
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                return Some(l);
            }
            jitter = if attempt == 0 { 1e-8 } else { jitter * 10.0 };
        }
        None
    };
    let solve_chol = |l: &[f64], rhs: &[f64]| -> Vec<f64> {
        let mut x = rhs.to_vec();
        for r in 0..dim {
            let mut s = x[r];
            for k in 0..r {
                s -= l[r * dim + k] * x[k];
            }
            x[r] = s / l[r * dim + r];
        }
        for r in (0..dim).rev() {
            let mut s = x[r];
            for k in (r + 1)..dim {
                s -= l[k * dim + r] * x[k];
            }
            x[r] = s / l[r * dim + r];
        }
        x
    };

    let mut h_sym = vec![0.0; dim * dim];
    let mut h_reg = vec![0.0; dim * dim];
    let mut tr_h = 0.0;
    for r in 0..dim {
        for c in 0..dim {
            let sym = f64::midpoint(h[r * dim + c], h[c * dim + r]);
            h_sym[r * dim + c] = sym;
            h_reg[r * dim + c] = if r == c { sym + ridge } else { sym };
        }
        tr_h += h_sym[r * dim + r];
    }

    let eta_g = if let Some(lh) = chol(&h_reg) {
        let mut tr = 0.0;
        for c in 0..dim {
            let col: Vec<f64> = (0..dim).map(|r| j[r * dim + c]).collect();
            let sol = solve_chol(&lh, &col);
            tr += sol[c];
        }
        let inf = tr / (dim as f64);
        if !inf.is_finite() || inf <= 1.0 {
            1.0
        } else {
            (1.0 / inf).clamp(eta_min, 1.0)
        }
    } else {
        1.0
    };

    let mut j_reg = j;
    for r in 0..dim {
        j_reg[r * dim + r] += ridge;
    }
    let eta_l = if !tr_h.is_finite() || tr_h <= 0.0 {
        1.0
    } else if let Some(lj) = chol(&j_reg) {
        let mut tr_num = 0.0;
        for c in 0..dim {
            let col: Vec<f64> = (0..dim).map(|r| h_sym[r * dim + c]).collect();
            let sol = solve_chol(&lj, &col);
            for r in 0..dim {
                tr_num += h_sym[c * dim + r] * sol[r];
            }
        }
        let e = tr_num / tr_h;
        if e.is_finite() {
            e.clamp(eta_min, 1.0)
        } else {
            1.0
        }
    } else {
        1.0
    };

    (eta_g, eta_l)
}

#[test]
fn godambe_and_lyddon_bad_conditions_and_parity() {
    let mut rng = Substream::new(98765, PhaseDomain::Pilot, 0, 0);

    // 1. D = 1, 2, 32 well-conditioned and anisotropic parity (< 1e-12).
    for &dim in &[1_usize, 2, 32] {
        let n_obs = 80_usize;
        let mut g = vec![0.0; n_obs * dim];
        rng.fill_normal_f64(&mut g);
        // Scale gradients up so inflation > 1 and eta < 1.
        for x in &mut g {
            *x *= 2.5;
        }
        let mut h = vec![0.0; dim * dim];
        for r in 0..dim {
            h[r * dim + r] = (n_obs as f64) * (1.0 + 0.1 * (r as f64));
            if r + 1 < dim {
                h[r * dim + (r + 1)] = (n_obs as f64) * 0.2;
                h[(r + 1) * dim + r] = (n_obs as f64) * 0.2;
            }
        }
        let got_g = godambe_sandwich_eta(&g, n_obs, &h, dim, 0.01, 1e-4).unwrap();
        let got_l = lyddon_fisher_eta(&g, n_obs, &h, dim, 0.01, 1e-4).unwrap();
        let (ref_g, ref_l) = scalar_ref_godambe_lyddon(&g, n_obs, &h, dim, 0.01, 1e-4);
        assert!(
            (got_g - ref_g).abs() < 1e-12,
            "D={dim} godambe mismatch: got {got_g:.15} vs ref {ref_g:.15}"
        );
        assert!(
            (got_l - ref_l).abs() < 1e-12,
            "D={dim} lyddon mismatch: got {got_l:.15} vs ref {ref_l:.15}"
        );
    }

    // 2. Singular rank-1 H and ill-conditioned H (cond = 1e10) with ridge = 0 and tiny ridge.
    let dim = 8_usize;
    let n_obs = 24_usize;
    let mut g = vec![0.0; n_obs * dim];
    rng.fill_normal_f64(&mut g);
    let mut h_sing = vec![0.0; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            h_sing[r * dim + c] = ((r + 1) as f64) * ((c + 1) as f64);
        }
    }
    for &ridge in &[0.0, 1e-10] {
        let got_g = godambe_sandwich_eta(&g, n_obs, &h_sing, dim, 0.02, ridge).unwrap();
        let got_l = lyddon_fisher_eta(&g, n_obs, &h_sing, dim, 0.02, ridge).unwrap();
        let (ref_g, ref_l) = scalar_ref_godambe_lyddon(&g, n_obs, &h_sing, dim, 0.02, ridge);
        assert!(got_g.is_finite() && (0.02..=1.0).contains(&got_g));
        assert!(got_l.is_finite() && (0.02..=1.0).contains(&got_l));
        assert!(
            (got_g - ref_g).abs() < 1e-11,
            "singular H ridge={ridge}: godambe {got_g} vs {ref_g}"
        );
        assert!(
            (got_l - ref_l).abs() < 1e-11,
            "singular H ridge={ridge}: lyddon {got_l} vs {ref_l}"
        );
    }

    // 3. Ill-conditioned diagonal H (cond = 1e10) and rank-deficient J (n_obs = 2 < dim = 8).
    let mut h_ill = vec![0.0; dim * dim];
    for r in 0..dim {
        h_ill[r * dim + r] = 10.0_f64.powf(-5.0 + 10.0 * (r as f64) / ((dim - 1) as f64));
    }
    let g_low_rank = &g[..2 * dim];
    let got_g = godambe_sandwich_eta(g_low_rank, 2, &h_ill, dim, 0.01, 1e-6).unwrap();
    let got_l = lyddon_fisher_eta(g_low_rank, 2, &h_ill, dim, 0.01, 1e-6).unwrap();
    let (ref_g, ref_l) = scalar_ref_godambe_lyddon(g_low_rank, 2, &h_ill, dim, 0.01, 1e-6);
    assert!(
        (got_g - ref_g).abs() < 1e-11,
        "ill H godambe {got_g} vs {ref_g}"
    );
    assert!(
        (got_l - ref_l).abs() < 1e-11,
        "ill H lyddon {got_l} vs {ref_l}"
    );

    // 4. n_obs = 0 edge case.
    let g_empty: [f64; 0] = [];
    assert_eq!(
        godambe_sandwich_eta(&g_empty, 0, &h_ill, dim, 0.01, 1e-4).unwrap(),
        1.0
    );
    let el0 = lyddon_fisher_eta(&g_empty, 0, &h_ill, dim, 0.01, 1e-4).unwrap();
    assert!(el0.is_finite() && (0.01..=1.0).contains(&el0));
}

#[test]
fn cascade_pde_stiff_nonsymmetric_and_ill_conditioned() {
    // 1. expm inverse and semigroup identities on stiff non-symmetric matrices across d = 1, 2, 16, 32.
    let dims: &[usize] = if RELEASE {
        &[1, 2, 16, 32]
    } else {
        &[1, 2, 16]
    };
    for &d in dims {
        let a = Mat::from_fn(d, d, |i, j| {
            if i == j {
                -(0.05 + 8.0 * (i as f64) / (d.max(2) as f64))
            } else if i + 1 == j {
                2.5
            } else if j + 1 == i {
                -2.5
            } else {
                0.05 * ((i as f64 - j as f64).sin()) / (d as f64)
            }
        });
        let neg_a = Mat::from_fn(d, d, |i, j| -a[(i, j)]);
        let half_a = Mat::from_fn(d, d, |i, j| 0.5 * a[(i, j)]);
        let ea = expm(&a);
        let ena = expm(&neg_a);
        let eha = expm(&half_a);

        // Verify expm(0.5 A)^2 == expm(A) to < 1e-11 relative.
        let mut max_err_semi = 0.0_f64;
        let mut max_norm = 1.0_f64;
        for i in 0..d {
            for j in 0..d {
                let mut prod = 0.0;
                for k in 0..d {
                    prod += eha[(i, k)] * eha[(k, j)];
                }
                max_err_semi = max_err_semi.max((prod - ea[(i, j)]).abs());
                max_norm = max_norm.max(ea[(i, j)].abs());
            }
        }
        assert!(
            max_err_semi <= 1e-11 * max_norm,
            "d={d}: expm semigroup error {max_err_semi:e} (norm {max_norm:e})"
        );

        // Verify expm(A) * expm(-A) == I (scaled by condition number of expm).
        let mut max_inv_err = 0.0_f64;
        let mut norm_ena = 1.0_f64;
        for i in 0..d {
            for j in 0..d {
                norm_ena = norm_ena.max(ena[(i, j)].abs());
                let mut prod = 0.0;
                for k in 0..d {
                    prod += ea[(i, k)] * ena[(k, j)];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                max_inv_err = max_inv_err.max((prod - want).abs());
            }
        }
        assert!(
            max_inv_err <= 1e-10 * norm_ena,
            "d={d}: expm(A)*expm(-A) - I error {max_inv_err:e} (norm_ena={norm_ena:e})"
        );
    }

    // 2. Fokker-Planck with stiff non-symmetric A and ill-conditioned Sigma (cond = 1e5).
    for &d in &[1_usize, 2, 16] {
        let mut a = vec![0.0; d * d];
        let mut sigma = vec![0.0; d * d];
        let mu = vec![0.0; d];
        for i in 0..d {
            a[i * d + i] = 0.1 + 5.0 * (i as f64) / (d.max(2) as f64);
            if i + 1 < d {
                a[i * d + (i + 1)] = 1.5;
                a[(i + 1) * d + i] = -1.5;
            }
            sigma[i * d + i] = 10.0_f64.powf(-5.0 * (i as f64) / (d.max(2) as f64));
        }
        let spec = CascadePdeSpec {
            kind: PdeKind::FokkerPlanck,
            dim: d,
            domain_lo: vec![-2.0; d],
            domain_hi: vec![2.0; d],
            t_horizon: 0.5,
            boundary_time: 0.0,
            params: PdeParams {
                a: a.clone(),
                sigma: sigma.clone(),
                mu: mu.clone(),
                ..Default::default()
            },
            seed: 7,
            n_qmc: 128,
        };
        let mut solver = CascadePdeSolver::fit(spec, |x: &[f64]| {
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        })
        .expect("fit stiff FP");
        // Verify t = 0 reproduces initial log-density to < 1e-11 and t = 0.5 is finite.
        let x0: Vec<f64> = (0..d).map(|i| 0.1 * ((i as f64) - 0.5)).collect();
        let want0 = -0.5 * x0.iter().map(|v| v * v).sum::<f64>();
        let got0 = solver.evaluate(&x0, 0.0);
        assert!(
            (got0 - want0).abs() < 1e-11,
            "d={d} t=0 mismatch: got {got0} vs {want0}"
        );
        let got_t = solver.evaluate(&x0, 0.5);
        assert!(got_t.is_finite(), "d={d} t=0.5 non-finite: {got_t}");
    }

    // 3. Black-Scholes fit_linear_parabolic (QmcControlVariate) at d = 16 matches closed form.
    let d_bs = 16_usize;
    let mut cov = vec![0.0; d_bs * d_bs];
    for i in 0..d_bs {
        cov[i * d_bs + i] = 0.25;
        if i + 1 < d_bs {
            cov[i * d_bs + (i + 1)] = 0.04;
            cov[(i + 1) * d_bs + i] = 0.04;
        }
    }
    let drift: Vec<f64> = (0..d_bs).map(|i| 0.05 - 0.005 * (i as f64)).collect();
    let r_rate = 0.03;
    let spec_bs = CascadePdeSpec {
        kind: PdeKind::BlackScholes,
        dim: d_bs,
        domain_lo: vec![-1.5; d_bs],
        domain_hi: vec![1.5; d_bs],
        t_horizon: 1.0,
        boundary_time: 1.0,
        params: PdeParams {
            r: r_rate,
            drift: drift.clone(),
            cov: cov.clone(),
            ..Default::default()
        },
        seed: 19,
        n_qmc: if RELEASE { 512 } else { 128 },
    };
    let (a0, b1) = (0.3, 0.4);
    let mut bs_solver = CascadePdeSolver::fit(spec_bs, move |x: &[f64]| {
        (a0 * x[0]).exp() * (b1 * x[1]).cos()
    })
    .expect("fit BS d=16");
    let x_eval = vec![0.2; d_bs];
    let t_eval = 0.4;
    let tau = 1.0 - t_eval;
    let got_bs = bs_solver.evaluate(&x_eval, t_eval);
    let m0 = x_eval[0] + tau * drift[0];
    let m1 = x_eval[1] + tau * drift[1];
    let s00 = tau * cov[0];
    let s01 = tau * cov[1];
    let s11 = tau * cov[d_bs + 1];
    let want_bs = (-r_rate * tau).exp()
        * (a0 * m0 + 0.5 * a0 * a0 * s00 - 0.5 * b1 * b1 * s11).exp()
        * (b1 * m1 + a0 * b1 * s01).cos();
    assert!(
        (got_bs - want_bs).abs() < 3e-3 * want_bs.abs().max(0.1),
        "BS d=16 got {got_bs} vs want {want_bs}"
    );
}

#[test]
fn sparse_logistic_hessian_cv_bad_conditions_and_far_from_xref() {
    let mut rng = Substream::new(2026_1601, PhaseDomain::Pilot, 0, 0);

    // 1. Far-from-x_ref stress test (||x - x_ref|| = 15..50) + multi-sparse-per-row + extreme features.
    let d = 18_usize;
    let n_dense = 4_usize;
    let n_sparse = d - n_dense;
    let n_obs = 180_usize;
    let mut rows = Vec::with_capacity(n_obs);
    let mut labels = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        let mut row = Vec::new();
        for c in 0..n_dense {
            // Mix extreme feature magnitudes up to ~15.
            let scale = if i % 19 == 0 { 6.0 } else { 0.8 };
            row.push((c, rng.normal_f64() * scale));
        }
        // Multiple sparse columns per row (2 or 3 sparse entries per row!)
        let s1 = n_dense + (i % n_sparse);
        let s2 = n_dense + ((i * 7 + 3) % n_sparse);
        row.push((s1, if i % 2 == 0 { 2.5 } else { -2.5 }));
        if s2 != s1 {
            row.push((s2, 1.5));
        }
        if i % 5 == 0 {
            let s3 = n_dense + ((i * 11 + 5) % n_sparse);
            if s3 != s1 && s3 != s2 {
                row.push((s3, -3.0));
            }
        }
        let y = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
        rows.push(row);
        labels.push(y);
    }

    for &precond in &[true, false] {
        let oracle = SparseLogisticSubsampleOracle::new(d, &rows, &labels, 2.0, 0.05)
            .with_subsample_threshold(40)
            .with_preconditioning(precond);

        // Shift init_x far from x_ref = 0 with ||x - x_ref|| = 15 and 50.
        for &radius in &[15.0_f64, 50.0_f64] {
            let coord_val = radius / (d as f64).sqrt();
            let init_x: Vec<f64> = (0..d)
                .map(|j| if j % 2 == 0 { coord_val } else { -coord_val })
                .collect();
            let cfg = StickyZigZagConfig {
                total_time: if RELEASE { 15.0 } else { 3.0 },
                burnin_time: 0.5,
                max_events: 500_000,
                seed: 7001,
                chain_id: 0,
                n_snapshots: 0,
                init_x: Some(init_x),
                init_sign: None,
            };
            let res = run_sticky_zigzag(&oracle, &cfg);
            assert_eq!(
                res.n_bound_violations, 0,
                "precond={precond}, radius={radius}: expected 0 bound violations, got {} (events={})",
                res.n_bound_violations, res.n_events
            );
            assert!(res.posterior_mean.iter().all(|v| v.is_finite()));
        }
    }

    // 2. Posterior accuracy & 0 bound violations on mixed dense + sparse categorical problem
    //    under BOTH `fit_map_reference` (sparse x_ref) and dense unpenalized `x_ref`.
    let d2 = 36_usize;
    let n_cont2 = 4_usize;
    let n_cat2 = d2 - n_cont2;
    let n_obs2 = if RELEASE { 1600 } else { 640 };
    let mut beta_true = vec![0.0_f64; d2];
    beta_true[0] = 1.8;
    beta_true[1] = -1.7;
    beta_true[n_cont2] = 2.4;
    beta_true[n_cont2 + 1] = -2.3;

    let mut rows2 = Vec::with_capacity(n_obs2);
    let mut labels2 = Vec::with_capacity(n_obs2);
    for i in 0..n_obs2 {
        let mut row = Vec::with_capacity(n_cont2 + 1);
        let mut eta = 0.0;
        for c in 0..n_cont2 {
            let x_ic = rng.normal_f64() * 0.7;
            row.push((c, x_ic));
            eta += x_ic * beta_true[c];
        }
        let cat = n_cont2 + (i % n_cat2);
        row.push((cat, 1.0));
        eta += beta_true[cat];
        let p = 1.0 / (1.0 + (-eta).exp());
        rows2.push(row);
        labels2.push(if rng.uniform_f64() < p { 1.0 } else { 0.0 });
    }

    let mut oracle_map = SparseLogisticSubsampleOracle::new(d2, &rows2, &labels2, 2.0, 0.02);
    oracle_map.fit_map_reference(15);
    let dense_xref: Vec<f64> = (0..d2)
        .map(|j| {
            if beta_true[j] == 0.0 {
                0.15
            } else {
                beta_true[j] * 0.8
            }
        })
        .collect();
    let oracle_dense_ref = SparseLogisticSubsampleOracle::new(d2, &rows2, &labels2, 2.0, 0.02)
        .with_reference_point(dense_xref);

    let cfg2 = StickyZigZagConfig {
        total_time: if RELEASE { 120.0 } else { 60.0 },
        burnin_time: if RELEASE { 30.0 } else { 15.0 },
        max_events: 2_000_000,
        seed: 8888,
        chain_id: 0,
        n_snapshots: 0,
        init_x: None,
        init_sign: None,
    };
    let res_map = run_sticky_zigzag(&oracle_map, &cfg2);
    let res_dense = run_sticky_zigzag(&oracle_dense_ref, &cfg2);

    assert_eq!(res_map.n_bound_violations, 0);
    assert_eq!(res_dense.n_bound_violations, 0);

    for (label, res) in [("fit_map_ref", &res_map), ("dense_ref", &res_dense)] {
        assert!(
            res.inclusion_probs[0] > 0.90 && res.posterior_mean[0] > 0.8,
            "{label} col 0: p={:.3} mean={:.3}",
            res.inclusion_probs[0],
            res.posterior_mean[0]
        );
        assert!(
            res.inclusion_probs[1] > 0.90 && res.posterior_mean[1] < -0.8,
            "{label} col 1: p={:.3} mean={:.3}",
            res.inclusion_probs[1],
            res.posterior_mean[1]
        );
        assert!(
            res.inclusion_probs[n_cont2] > 0.70 && res.posterior_mean[n_cont2] > 0.8,
            "{label} sparse signal +: p={:.3} mean={:.3}",
            res.inclusion_probs[n_cont2],
            res.posterior_mean[n_cont2]
        );
        assert!(
            res.inclusion_probs[n_cont2 + 1] > 0.70 && res.posterior_mean[n_cont2 + 1] < -0.8,
            "{label} sparse signal -: p={:.3} mean={:.3}",
            res.inclusion_probs[n_cont2 + 1],
            res.posterior_mean[n_cont2 + 1]
        );
    }

    // Both x_ref choices must target the exact same posterior (mean agreement on dense coords
    // and low average null inclusion across sparse null coords).
    for j in 0..n_cont2 {
        assert!(
            (res_map.posterior_mean[j] - res_dense.posterior_mean[j]).abs() < 0.35,
            "dense posterior mean mismatch at col {j}: map={:.3} vs dense={:.3}",
            res_map.posterior_mean[j],
            res_dense.posterior_mean[j]
        );
    }
    for (label, res) in [("fit_map_ref", &res_map), ("dense_ref", &res_dense)] {
        let null_inc: f64 = (0..d2)
            .filter(|&j| beta_true[j] == 0.0)
            .map(|j| res.inclusion_probs[j])
            .sum::<f64>()
            / ((d2 - 4) as f64);
        assert!(
            null_inc < 0.25,
            "{label} average null inclusion prob {null_inc:.3} should stay low"
        );
    }
}
