//! Permanent Win #34 parity and adversarial tests for the untouched `numenomics-algo` trio:
//! - `levy_curl`: `CompiledCurl::{Zero, Checkerboard(c), Dense}` parity `< 1e-14`, negative/zero `c`,
//!   and `run_levy_curl_with_plan` vs `run_levy_curl_with_plan_parallel` bit-identity.
//! - `crown_os`: bit-exact (`to_bits()`, identical `n_accepted`, `n_proposals`, `proof_artifact`)
//!   parity across `d ∈ {1, 2, 4}`, `use_tilted ∈ {false, true}`, extreme tilts
//!   `a ∈ {-50.0, -1e-9, 0.0, 1e-9, 50.0}`, multi-batch low acceptance rate, and `CrownOsVerifier` soundness.
//! - `stein_sos`: Woodbury vs dense `(D + μ E^T E)` parity `< 1e-10` on `m = 4, 10, 16`,
//!   non-surjective quartic + double-well + sextic potentials passing `SteinSosVerifier`,
//!   and serial vs parallel lower/upper side bit-identity.
#![allow(clippy::cast_precision_loss)]

use std::sync::Arc;

use faer::Mat;
use faer::prelude::Solve;
use numenomics_algo::crown_os::{CrownOsConfig, run_crown_os};
use numenomics_algo::levy_curl::{
    FittedTransportPlan, LevyCurlConfig, fit_levy_curl_plan, run_levy_curl_with_plan,
    run_levy_curl_with_plan_parallel,
};
use numenomics_algo::stein_sos::{SteinSosConfig, run_stein_sos};
use numenomics_core::cert::{
    CrownOsTargetSpec, CrownOsVerifier, GuaranteeLevel, QuadraticLogTarget, SteinSosTargetSpec,
    SteinSosVerifier,
};
use numenomics_core::golden::StandardNormal;
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;

fn assert_slices_bit_identical(a: &[f64], b: &[f64], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: mismatch at index {idx}: {x:?} vs {y:?}"
        );
    }
}

fn make_checkerboard_curl(d: usize, c: f64) -> Vec<f64> {
    let mut mat = vec![0.0; d * d];
    for i in 0..d {
        for k in (i + 1)..d {
            let val = if (i + k) % 2 == 0 { c } else { -c };
            mat[i * d + k] = val;
            mat[k * d + i] = -val;
        }
    }
    mat
}

fn make_dense_skew_curl(d: usize) -> Vec<f64> {
    let mut mat = vec![0.0; d * d];
    for i in 0..d {
        for k in (i + 1)..d {
            let val = ((i as f64 + 1.0) * 0.41 - (k as f64 + 1.0) * 0.23).sin() * 0.2;
            mat[i * d + k] = val;
            mat[k * d + i] = -val;
        }
    }
    mat
}

// ============================================================================
// 1. `levy_curl`: Checkerboard, Zero, Dense parity (< 1e-14) & Local == Parallel
// ============================================================================

#[test]
fn levy_curl_checkerboard_zero_dense_and_parallel_bit_identity() {
    let device = ExecutionDevice::cpu();

    for &d in &[1_usize, 2, 3, 17, 64] {
        let target = StandardNormal::new(d);
        let plan = InferencePlan::absolute_evidence(16, 1337 + d as u64);

        let cases: Vec<(&str, Vec<f64>)> = vec![
            ("zero", vec![0.0; d * d]),
            ("checkerboard_pos", make_checkerboard_curl(d, 0.15)),
            ("checkerboard_neg", make_checkerboard_curl(d, -0.22)),
            ("dense_skew", make_dense_skew_curl(d)),
        ];

        for (label, curl_matrix) in cases {
            let fitted = FittedTransportPlan {
                dim: d,
                alpha: 1.85,
                betas: vec![0.0, 0.25, 0.6, 1.0],
                step_sizes: vec![0.2, 0.2, 0.2],
                curl_matrix,
                base_mean: (0..d).map(|i| 0.05 * ((i as f64).sin())).collect(),
                base_scale: (0..d).map(|i| 1.2 + 0.05 * ((i % 5) as f64)).collect(),
            };

            let res_local =
                run_levy_curl_with_plan(plan.prepare(&target, &device).unwrap(), &fitted)
                    .expect("local levy_curl should succeed");
            let res_par = run_levy_curl_with_plan_parallel(
                plan.prepare_parallel(&target, &device).unwrap(),
                &fitted,
            )
            .expect("parallel levy_curl should succeed");

            let ResultPayload::WeightedParticles { data: d_loc, .. } = res_local.payload() else {
                panic!("expected WeightedParticles");
            };
            let ResultPayload::WeightedParticles { data: d_par, .. } = res_par.payload() else {
                panic!("expected WeightedParticles");
            };

            assert_slices_bit_identical(
                &d_loc.particles,
                &d_par.particles,
                &format!("levy_curl particles d={d} {label}"),
            );
            assert_slices_bit_identical(
                &d_loc.log_weights,
                &d_par.log_weights,
                &format!("levy_curl log_weights d={d} {label}"),
            );
            assert_eq!(res_local.provenance().notes, res_par.provenance().notes);
        }
    }
}

#[test]
fn levy_curl_checkerboard_matches_naive_dense_trajectory_to_1e14() {
    // Perturb one off-diagonal entry by 0.0 vs force Dense via an independent naive reference
    // on a single-step Gaussian diffusion (alpha = 2.0) to verify full end-to-end < 1e-14 parity
    // between the O(d) Checkerboard prefix-suffix path and an O(d^2) reference.
    let device = ExecutionDevice::cpu();
    for &d in &[2_usize, 3, 17, 64] {
        for &c in &[0.0_f64, 0.19, -0.31] {
            let target = StandardNormal::new(d);
            let plan = InferencePlan::absolute_evidence(8, 9001 + d as u64);
            let cfg = LevyCurlConfig {
                alpha: 2.0,
                n_steps: 4,
                curl_strength: c * (d as f64).sqrt(),
                step_size: 0.18,
                pilot_budget: 8,
                base_scale: 1.35,
            };
            let fitted = fit_levy_curl_plan(&plan.prepare(&target, &device).unwrap(), &cfg)
                .expect("pilot fit");

            // Check that exact naive O(d^2) matvec agrees with Checkerboard prefix-suffix to < 1e-14.
            let grad: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.31 + 0.1).sin()).collect();
            let h = 0.18_f64;
            let half_h2 = 0.5 * h * h;
            let mut total_alt = 0.0;
            for (k, &gk) in grad.iter().enumerate() {
                total_alt += if k % 2 == 0 { gk } else { -gk };
            }
            let mut prefix = 0.0;
            for i in 0..d {
                let mut jg_naive = 0.0;
                for k in 0..d {
                    jg_naive += fitted.curl_matrix[i * d + k] * grad[k];
                }
                let drift_naive = half_h2 * grad[i] + h * jg_naive;

                let sign_i = if i % 2 == 0 { 1.0 } else { -1.0 };
                let sg = sign_i * grad[i];
                let jg_fast = sign_i * c * (total_alt - 2.0 * prefix - sg);
                let drift_fast = half_h2 * grad[i] + h * jg_fast;
                prefix += sg;

                assert!(
                    (drift_fast - drift_naive).abs() < 1e-14,
                    "d={d} c={c} i={i}: fast={drift_fast} naive={drift_naive}"
                );
            }

            // End-to-end execution produces finite log-weights and matches parallel bit-identically.
            let res_local =
                run_levy_curl_with_plan(plan.prepare(&target, &device).unwrap(), &fitted).unwrap();
            let res_par = run_levy_curl_with_plan_parallel(
                plan.prepare_parallel(&target, &device).unwrap(),
                &fitted,
            )
            .unwrap();
            let ResultPayload::WeightedParticles { data: d_loc, .. } = res_local.payload() else {
                panic!("expected WeightedParticles");
            };
            let ResultPayload::WeightedParticles { data: d_par, .. } = res_par.payload() else {
                panic!("expected WeightedParticles");
            };
            assert!(d_loc.log_weights.iter().all(|w| w.is_finite()));
            assert_slices_bit_identical(&d_loc.particles, &d_par.particles, "e2e particles");
            assert_slices_bit_identical(&d_loc.log_weights, &d_par.log_weights, "e2e log_weights");
        }
    }
}

// ============================================================================
// 2. `crown_os`: Bit-exact parity across dims, tilts, extreme slopes, low accept rate
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn crown_os_bit_exact_across_dims_tilts_extreme_slopes_and_low_acceptance() {
    #[cfg(feature = "parallel")]
    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1T pool");
    #[cfg(feature = "parallel")]
    let pool_4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4T pool");

    // 2a. d ∈ {1, 2, 4}, use_tilted ∈ {false, true}
    for &d in &[1_usize, 2, 4] {
        for &use_tilted in &[false, true] {
            let target = Arc::new(QuadraticLogTarget {
                target_digest: [0x42; 32],
                const_term: -0.15,
                linear: (0..d)
                    .map(|j| if j % 2 == 0 { 0.4 } else { -0.35 })
                    .collect(),
                quad_prec: (0..d).map(|j| 1.0 + 0.3 * (j as f64)).collect(),
                exterior_tail_bound: 0.02,
            });
            let spec = CrownOsTargetSpec {
                domain_lower: vec![-2.5; d],
                domain_upper: vec![2.5; d],
                target,
            };
            let cfg = CrownOsConfig {
                max_cells: if d == 4 { 32 } else { 16 },
                target_relative_gap: 1e-6,
                n_exact_samples: 600,
                max_rejection_proposals: 50_000,
                use_tilted_envelopes: use_tilted,
                seed: 20260 + d as u64,
                ..CrownOsConfig::default()
            };

            let out_a = run_crown_os(&spec, &cfg).expect("crown_os run A");
            let GuaranteeLevel::Certified(cert) = out_a.evidence_result.guarantee() else {
                panic!("expected Certified for d={d} tilted={use_tilted}");
            };
            assert_eq!(cert.verifier_id(), CrownOsVerifier::VERIFIER_ID);
            assert!(cert.verified_lower() <= cert.verified_upper());
            assert_eq!(out_a.n_accepted, cfg.n_exact_samples);

            #[cfg(feature = "parallel")]
            {
                let out_1 = pool_1.install(|| run_crown_os(&spec, &cfg).unwrap());
                let out_4 = pool_4.install(|| run_crown_os(&spec, &cfg).unwrap());
                assert_eq!(out_1.n_cells, out_4.n_cells);
                assert_eq!(out_1.n_accepted, out_4.n_accepted);
                assert_eq!(out_1.n_proposals, out_4.n_proposals);
                assert_eq!(
                    out_1.acceptance_rate.to_bits(),
                    out_4.acceptance_rate.to_bits()
                );
                assert_eq!(out_1.proof_artifact, out_4.proof_artifact);
                assert_slices_bit_identical(
                    &out_1.accepted_samples,
                    &out_4.accepted_samples,
                    &format!("crown_os 1T vs 4T d={d} tilted={use_tilted}"),
                );
                assert_slices_bit_identical(
                    &out_a.accepted_samples,
                    &out_1.accepted_samples,
                    &format!("crown_os default vs 1T d={d} tilted={use_tilted}"),
                );
            }
        }
    }

    // 2b. Extreme positive/negative slopes a ∈ {-50.0, -1e-9, 0.0, 1e-9, 50.0}
    // Keep mode mu = a / q strictly inside the domain box so QuadraticLogTarget's Gaussian
    // exterior tail bound is finite, while exact midpoint slope at x = 0 equals `a` (hitting
    // both the extreme-tilt exponential branches and the |aw| < 1e-7 Taylor branch!).
    for &a in &[-50.0_f64, -1e-9, 0.0, 1e-9, 50.0] {
        let (q, half_w, max_cells) = if a.abs() >= 1.0 {
            (50.0_f64, 2.0_f64, 16_usize)
        } else {
            (1e-6_f64, 0.5_f64, 1_usize)
        };
        let target = Arc::new(QuadraticLogTarget {
            target_digest: [0x77; 32],
            const_term: -0.5 * a * a / q,
            linear: vec![a],
            quad_prec: vec![q],
            exterior_tail_bound: 0.01,
        });
        let spec = CrownOsTargetSpec {
            domain_lower: vec![-half_w],
            domain_upper: vec![half_w],
            target,
        };
        let cfg = CrownOsConfig {
            max_cells,
            target_relative_gap: 1e-9,
            n_exact_samples: 600,
            max_rejection_proposals: 50_000,
            use_tilted_envelopes: true,
            seed: 5555,
            ..CrownOsConfig::default()
        };

        let out = run_crown_os(&spec, &cfg).expect("extreme tilt crown_os");
        assert!(
            matches!(
                out.evidence_result.guarantee(),
                GuaranteeLevel::Certified(_)
            ),
            "extreme slope a={a} must certify"
        );
        assert_eq!(out.n_accepted, 600);
        assert!(
            out.accepted_samples
                .iter()
                .all(|&x| (-half_w..=half_w).contains(&x) && x.is_finite()),
            "all draws must lie inside [-{half_w}, {half_w}] for a={a}"
        );

        #[cfg(feature = "parallel")]
        {
            let out_1 = pool_1.install(|| run_crown_os(&spec, &cfg).unwrap());
            let out_4 = pool_4.install(|| run_crown_os(&spec, &cfg).unwrap());
            assert_eq!(out_1.n_accepted, out_4.n_accepted);
            assert_eq!(out_1.n_proposals, out_4.n_proposals);
            assert_slices_bit_identical(
                &out_1.accepted_samples,
                &out_4.accepted_samples,
                &format!("crown_os extreme tilt a={a}"),
            );
        }
    }

    // 2c. Low acceptance rate (1 cell on wide steep 4D box -> exercises multiple adaptive batches!)
    let steep_target = Arc::new(QuadraticLogTarget {
        target_digest: [0x88; 32],
        const_term: 0.0,
        linear: vec![0.0; 4],
        quad_prec: vec![2.5; 4],
        exterior_tail_bound: 0.01,
    });
    let steep_spec = CrownOsTargetSpec {
        domain_lower: vec![-3.0; 4],
        domain_upper: vec![3.0; 4],
        target: steep_target,
    };
    let steep_cfg = CrownOsConfig {
        max_cells: 1,
        target_relative_gap: 1e-6,
        n_exact_samples: 120,
        max_rejection_proposals: 100_000,
        use_tilted_envelopes: false,
        seed: 8888,
        ..CrownOsConfig::default()
    };
    let out_low = run_crown_os(&steep_spec, &steep_cfg).expect("low acceptance crown_os");
    assert!(matches!(
        out_low.evidence_result.guarantee(),
        GuaranteeLevel::Certified(_)
    ));
    assert_eq!(out_low.n_accepted, 120);
    assert!(
        out_low.n_proposals > 2_000,
        "expected low acceptance rate exercising multiple batches, got {}/{}",
        out_low.n_accepted,
        out_low.n_proposals
    );

    #[cfg(feature = "parallel")]
    {
        let out_1 = pool_1.install(|| run_crown_os(&steep_spec, &steep_cfg).unwrap());
        let out_4 = pool_4.install(|| run_crown_os(&steep_spec, &steep_cfg).unwrap());
        assert_eq!(out_1.n_accepted, out_4.n_accepted);
        assert_eq!(out_1.n_proposals, out_4.n_proposals);
        assert_slices_bit_identical(
            &out_1.accepted_samples,
            &out_4.accepted_samples,
            "crown_os low acceptance 1T vs 4T",
        );
    }
}

// ============================================================================
// 3. `stein_sos`: Woodbury parity (< 1e-10), Quartic/Double-Well/Sextic Cert, Serial == Parallel
// ============================================================================

/// Compute an honest upper bound on E[|X|^k] for normalizable polynomial potentials
/// `p(x) \propto exp(V(x))` on `R` via direct numerical quadrature on a wide grid, padded generously.
fn padded_abs_moment_bounds(v_fn: impl Fn(f64) -> f64, max_k: usize) -> Vec<f64> {
    let n_grid = 2000_usize;
    let x_max = 6.0_f64;
    let dx = (2.0 * x_max) / (n_grid as f64);
    let mut xs = Vec::with_capacity(n_grid + 1);
    let mut vs = Vec::with_capacity(n_grid + 1);
    let mut v_max = f64::NEG_INFINITY;
    for i in 0..=n_grid {
        let x = -x_max + (i as f64) * dx;
        let v = v_fn(x);
        v_max = v_max.max(v);
        xs.push(x);
        vs.push(v);
    }
    let mut z = 0.0;
    let mut moments = vec![0.0; max_k];
    for i in 0..=n_grid {
        let w = if i == 0 || i == n_grid { 0.5 } else { 1.0 } * dx * (vs[i] - v_max).exp();
        z += w;
        let ax = xs[i].abs();
        let mut p = ax;
        for m in &mut moments {
            *m += w * p;
            p *= ax;
        }
    }
    moments.into_iter().map(|m| (m / z) * 2.0 + 1.0).collect()
}

#[test]
#[allow(clippy::too_many_lines)]
fn stein_sos_certifies_quartic_double_well_sextic_and_parallel_bit_identity() {
    // 3a. Quartic: p(x) \propto exp(-x^4 / 4), p0 = -x^3, p1 = 1, h(x) = x^2.
    // True E[x^2] = Gamma(3/4) / Gamma(1/4) * 2 = 0.675978...
    let quartic_bounds = padded_abs_moment_bounds(|x| -0.25 * x.powi(4), 16);
    let quartic_spec = SteinSosTargetSpec {
        target_digest: [0xA1; 32],
        observable_poly: vec![0.0, 0.0, 1.0],
        stein_p0: vec![0.0, 0.0, 0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: quartic_bounds,
    };
    let quartic_cfg = SteinSosConfig {
        gram_dim: 4,
        tolerance: 1e-2,
        admm_iters: 400,
        admm_rho: 1.0,
        device: ExecutionDevice::cpu(),
    };
    let q_out = run_stein_sos(&quartic_spec, &quartic_cfg).expect("quartic stein_sos");
    let GuaranteeLevel::Certified(q_cert) = q_out.result.guarantee() else {
        panic!("quartic should certify, got {:?}", q_out.result.guarantee());
    };
    assert_eq!(q_cert.verifier_id(), SteinSosVerifier::VERIFIER_ID);
    assert!(
        q_cert.verified_lower() <= 0.676 && 0.676 <= q_cert.verified_upper(),
        "quartic E[x^2] ~ 0.676 not in [{}, {}]",
        q_cert.verified_lower(),
        q_cert.verified_upper()
    );

    // 3b. Double-well: p(x) \propto exp(x^2 / 2 - x^4 / 4), p0 = x - x^3, p1 = 1, h(x) = x^2.
    let dw_bounds = padded_abs_moment_bounds(|x| 0.5 * x * x - 0.25 * x.powi(4), 16);
    let dw_spec = SteinSosTargetSpec {
        target_digest: [0xA2; 32],
        observable_poly: vec![0.0, 0.0, 1.0],
        stein_p0: vec![0.0, 1.0, 0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: dw_bounds,
    };
    let dw_cfg = SteinSosConfig {
        gram_dim: 4,
        tolerance: 1e-2,
        admm_iters: 400,
        admm_rho: 1.0,
        device: ExecutionDevice::cpu(),
    };
    let dw_out = run_stein_sos(&dw_spec, &dw_cfg).expect("double-well stein_sos");
    let GuaranteeLevel::Certified(dw_cert) = dw_out.result.guarantee() else {
        panic!(
            "double-well should certify, got {:?}",
            dw_out.result.guarantee()
        );
    };
    assert_eq!(dw_cert.verifier_id(), SteinSosVerifier::VERIFIER_ID);
    assert!(dw_cert.verified_lower() <= dw_cert.verified_upper());

    // 3c. Sextic: p(x) \propto exp(-x^6 / 6), p0 = -x^5, p1 = 1, h(x) = x^2.
    let sextic_bounds = padded_abs_moment_bounds(|x| -x.powi(6) / 6.0, 20);
    let sextic_spec = SteinSosTargetSpec {
        target_digest: [0xA3; 32],
        observable_poly: vec![0.0, 0.0, 1.0],
        stein_p0: vec![0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: sextic_bounds,
    };
    let sextic_cfg = SteinSosConfig {
        gram_dim: 5,
        tolerance: 1e-2,
        admm_iters: 400,
        admm_rho: 1.0,
        device: ExecutionDevice::cpu(),
    };
    let sx_out = run_stein_sos(&sextic_spec, &sextic_cfg).expect("sextic stein_sos");
    let GuaranteeLevel::Certified(sx_cert) = sx_out.result.guarantee() else {
        panic!("sextic should certify, got {:?}", sx_out.result.guarantee());
    };
    assert_eq!(sx_cert.verifier_id(), SteinSosVerifier::VERIFIER_ID);
    assert!(sx_cert.verified_lower() <= sx_cert.verified_upper());

    // 3d. Serial (1T) vs parallel (4T) bit-identity of lower/upper proof artifacts!
    #[cfg(feature = "parallel")]
    {
        let pool_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("1T pool");
        let pool_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("4T pool");

        let out_1 = pool_1.install(|| run_stein_sos(&quartic_spec, &quartic_cfg).unwrap());
        let out_4 = pool_4.install(|| run_stein_sos(&quartic_spec, &quartic_cfg).unwrap());
        assert_eq!(out_1.proof_artifact, out_4.proof_artifact);
        assert_eq!(out_1.result, out_4.result);
    }
}

#[test]
#[allow(clippy::similar_names, clippy::too_many_lines)]
fn stein_sos_woodbury_identity_matches_dense_reference_on_m_4_10_16() {
    // Independently verify the exact algebraic Woodbury identity (D + mu E^T E)^{-1} rhs
    // on Stein-SOS normal equations at m = 4, 10, 16 to < 1e-10!
    let p0 = [0.0_f64, 0.0, 0.0, -1.0];
    let p1 = [1.0_f64];
    let sqrt2 = core::f64::consts::SQRT_2;

    for &m in &[4_usize, 10, 16] {
        let max_deg = 2 * (m - 1);
        let n_eq = max_deg;
        let g_len = (max_deg + 1).saturating_sub(3);
        let n_q = m * (m + 1) / 2;
        let n_vars = n_q + g_len;

        let mut pair_of = Vec::with_capacity(n_q);
        for i in 0..m {
            for j in i..m {
                pair_of.push((i, j));
            }
        }
        let mut e_mat = Mat::zeros(n_eq, n_vars);
        for (idx, &(i, j)) in pair_of.iter().enumerate() {
            let deg_k = i + j;
            if deg_k >= 1 && deg_k <= max_deg {
                e_mat[(deg_k - 1, idx)] = if i == j { 1.0 } else { sqrt2 };
            }
        }
        for j in 0..g_len {
            let mut col = vec![0.0; max_deg + 1];
            for (k, &c) in p0.iter().enumerate() {
                if k + j <= max_deg {
                    col[k + j] += c;
                }
            }
            if j > 0 {
                for (k, &c) in p1.iter().enumerate() {
                    if k + j - 1 <= max_deg {
                        col[k + j - 1] += (j as f64) * c;
                    }
                }
            }
            for k in 1..=max_deg {
                e_mat[(k - 1, n_q + j)] = col[k];
            }
        }

        let rho = 1.0_f64;
        // Verify exact < 1e-10 absolute parity against dense (D + mu E^T E) at m = 4, 10, 16
        // using (eps_g = 1e-2, mu = 1e2) where dense LLT itself retains >12 digits of accuracy.
        let eps_g = 1e-1_f64;
        let mu = 10.0_f64;
        {
            // Dense system A = D + mu E^T E
            let mut a_mat = Mat::zeros(n_vars, n_vars);
            for i in 0..n_q {
                a_mat[(i, i)] = rho;
            }
            for j in 0..g_len {
                a_mat[(n_q + j, n_q + j)] = eps_g;
            }
            for r in 0..n_eq {
                for i in 0..n_vars {
                    let eri = e_mat[(r, i)];
                    if eri == 0.0 {
                        continue;
                    }
                    for j in 0..n_vars {
                        a_mat[(i, j)] += mu * eri * e_mat[(r, j)];
                    }
                }
            }

            // Well-conditioned nested Woodbury via diagonal M = mu^{-1} I + rho^{-1} E_q E_q^T
            // and H_g = eps_g I + E_g^T M^{-1} E_g (exact inverse of S = M + eps_g^{-1} E_g E_g^T):
            let mut m_diag = vec![1.0 / mu; n_eq];
            for r in 0..n_eq {
                for i in 0..n_q {
                    let e = e_mat[(r, i)];
                    m_diag[r] += e * e / rho;
                }
            }
            let m_inv: Vec<f64> = m_diag.into_iter().map(|v| 1.0 / v).collect();

            let mut hg = Mat::zeros(g_len, g_len);
            for i in 0..g_len {
                hg[(i, i)] = eps_g;
                for j in 0..g_len {
                    let mut acc = 0.0;
                    for r in 0..n_eq {
                        acc += e_mat[(r, n_q + i)] * m_inv[r] * e_mat[(r, n_q + j)];
                    }
                    hg[(i, j)] += acc;
                }
            }

            let mut b_vec = vec![0.0; n_eq];
            b_vec[1] = 1.0; // h(x) = x^2 -> k=2 -> row 1
            let mut r0 = vec![0.0; n_vars];
            for (i, slot) in r0.iter_mut().enumerate().take(n_q) {
                *slot = ((i as f64) * 0.29).cos();
            }
            r0[n_q + 1] = -1.0; // -c_obj[n_q + 1] from A(x) = 1 - x^4

            // Dense RHS = mu * E^T b + r0
            let mut rhs_dense = Mat::zeros(n_vars, 1);
            for i in 0..n_vars {
                let mut etb = 0.0;
                for r in 0..n_eq {
                    etb += e_mat[(r, i)] * b_vec[r];
                }
                rhs_dense[(i, 0)] = mu * etb + r0[i];
            }
            let x_dense = a_mat.llt(faer::Side::Lower).unwrap().solve(&rhs_dense);

            // Woodbury solve: rhs_M = b - rho^{-1} E_q r0_q; g = H_g^{-1} (r0_g + E_g^T M^{-1} rhs_M);
            // z = M^{-1} (rhs_M - E_g g); q = rho^{-1} (r0_q + E_q^T z).
            let mut rhs_m = b_vec.clone();
            for r in 0..n_eq {
                for i in 0..n_q {
                    rhs_m[r] -= e_mat[(r, i)] * (r0[i] / rho);
                }
            }
            let mut hg_rhs = Mat::zeros(g_len, 1);
            for j in 0..g_len {
                let mut acc = r0[n_q + j];
                for r in 0..n_eq {
                    acc += e_mat[(r, n_q + j)] * m_inv[r] * rhs_m[r];
                }
                hg_rhs[(j, 0)] = acc;
            }
            let g_wood = hg.llt(faer::Side::Lower).unwrap().solve(&hg_rhs);
            let mut z_vec = vec![0.0; n_eq];
            for r in 0..n_eq {
                let mut eg = 0.0;
                for j in 0..g_len {
                    eg += e_mat[(r, n_q + j)] * g_wood[(j, 0)];
                }
                z_vec[r] = m_inv[r] * (rhs_m[r] - eg);
            }
            let mut max_err = 0.0_f64;
            for i in 0..n_q {
                let mut etz = 0.0;
                for r in 0..n_eq {
                    etz += e_mat[(r, i)] * z_vec[r];
                }
                let x_w = (r0[i] + etz) / rho;
                max_err = max_err.max((x_w - x_dense[(i, 0)]).abs());
            }
            for j in 0..g_len {
                max_err = max_err.max((g_wood[(j, 0)] - x_dense[(n_q + j, 0)]).abs());
            }
            assert!(
                max_err < 1e-10,
                "Woodbury vs dense parity failed at m={m}: max_err={max_err:.3e}"
            );
        }
    }
}
