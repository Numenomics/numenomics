//! Permanent parity and adversarial tests for Win #28 (`dispatcher.rs` + `symmetry.rs`).
//!
//! Covers:
//! - Bit-exact (`to_bits()`) parity of parallel `dispatcher::back_sample` across
//!   `N = 0, 1, 7, 128` and `d_elim = 1, 4, 16`.
//! - Bit-exact (`diff == 0.0` / `to_bits()`) parity of parallel `exterior_tail_2d`
//!   with hoisted log-widths across small/large `N`, asymmetric/extreme bounds, and
//!   bad-condition rejections.
//! - `t1_admission` cache parity across accepted (`FullSpace` & `BoxConditional`) and
//!   rejected `T1` plans.
//! - `< 1e-13` trajectory parity of fused `reflected_leapfrog_trajectory_metric` vs
//!   unfused `2L + 1` reference WITH active sign-flip, permutation, and hyperoctahedral
//!   wall reflections, exact `L + 1` evaluation counts, multi-step reversibility,
//!   `canonicalize` / `is_canonical` edge cases, and bit-exact `pushforward_uniform_group`.
//!
//! Also includes an `#[ignore]` release benchmark harness (`bench_win28_after`).

#![allow(
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use numenomics_cert_pdmp::enclosure::ResidualEnclosureTarget;
use numenomics_core::rng::PhaseDomain;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
use numenomics_ir::interval::Interval;
use numenomics_ir::planner::{PlannerConfig, compile};
use numenomics_ir::scalar::Real;
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_vnext::dispatcher::{IrEnclosureTarget, back_sample, dispatch, infer};
use numenomics_vnext::laws::{CertifiedScope, HardwareProfile, RequestedTier, UserContract};
use numenomics_vnext::sampling::{self, StreamTag};
use numenomics_vnext::symmetry::{
    FoldedDomainTarget, FundamentalDomainTarget, SymmetryError, SymmetryGroup, SymmetryKind,
    reflected_leapfrog_step_metric, reflected_leapfrog_trajectory_metric,
    run_fundamental_domain_hmc,
};
use numenomics_vnext::target::{FnTarget, Target};
use numenomics_vnext::tce::TceConfig;
use numenomics_vnext::tce::proposal::GaussianProposal;
use numenomics_vnext::types::{
    ClaimKind, ModelInput, Route, RunDiagnostics, TvSubject, VNextResult,
};

fn build_ar1_gaussian_graph(d_elim: usize) -> FactorGraph {
    let mut g = FactorGraph::new();
    let sigma = g
        .add_block(
            "sigma",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let x = g
        .add_block("x", VarType::Continuous, &[d_elim], false)
        .unwrap();
    g.add_factor(
        "sigma_prior",
        FactorKind::Normal,
        &[g.var(sigma, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "x0_prior",
        FactorKind::Normal,
        &[g.var(x, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    for t in 1..d_elim {
        g.add_factor(
            format!("ar1[{t}]"),
            FactorKind::Normal,
            &[g.var(x, t), Expr::c(0.8) * g.var(x, t - 1), Expr::c(0.5)],
        )
        .unwrap();
    }
    for t in 0..d_elim {
        let y_obs = ((t as f64) * 0.37).sin();
        g.add_factor(
            format!("obs[{t}]"),
            FactorKind::Normal,
            &[Expr::c(y_obs), g.var(x, t), g.var(sigma, 0)],
        )
        .unwrap();
    }
    g
}

fn build_2d_logistic_graph(n_obs: usize) -> FactorGraph {
    let mut g = FactorGraph::new();
    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let beta = g
        .add_block("beta", VarType::Continuous, &[], false)
        .unwrap();
    g.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[g.var(mu, 0), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    g.add_factor(
        "beta_prior",
        FactorKind::Normal,
        &[g.var(beta, 0), Expr::c(0.0), Expr::c(1.5)],
    )
    .unwrap();
    for i in 0..n_obs {
        let xi = ((i as f64) / (n_obs.max(1) as f64) - 0.5) * 2.0;
        let y = (i % 3) != 0;
        g.add_factor(
            format!("lik[{i}]"),
            FactorKind::BernoulliLogit { y },
            &[g.var(mu, 0) + Expr::c(xi) * g.var(beta, 0)],
        )
        .unwrap();
    }
    g
}

fn ring_target_counted(
    dim: usize,
    block_dim: usize,
    n_blocks: usize,
    evals: &Arc<AtomicU64>,
) -> impl Target {
    let e1 = Arc::clone(evals);
    let e2 = Arc::clone(evals);
    FnTarget::new(
        dim,
        move |x: &[f64]| {
            e1.fetch_add(1, Ordering::Relaxed);
            let mut v = 0.0;
            for h in 0..n_blocks {
                let r2: f64 = x[h * block_dim..(h + 1) * block_dim]
                    .iter()
                    .map(|y| y * y)
                    .sum();
                v -= 0.5 * (r2 - 1.0) * (r2 - 1.0);
            }
            let covered = n_blocks * block_dim;
            v -= 0.5 * x[covered..].iter().map(|y| y * y).sum::<f64>();
            v
        },
        move |x: &[f64], grad: &mut [f64]| {
            e2.fetch_add(1, Ordering::Relaxed);
            let mut v = 0.0;
            for h in 0..n_blocks {
                let r2: f64 = x[h * block_dim..(h + 1) * block_dim]
                    .iter()
                    .map(|y| y * y)
                    .sum();
                v -= 0.5 * (r2 - 1.0) * (r2 - 1.0);
                for j in 0..block_dim {
                    grad[h * block_dim + j] = -2.0 * (r2 - 1.0) * x[h * block_dim + j];
                }
            }
            let covered = n_blocks * block_dim;
            for (i, &xi) in x[covered..].iter().enumerate() {
                grad[covered + i] = -xi;
            }
            v - 0.5 * x[covered..].iter().map(|y| y * y).sum::<f64>()
        },
    )
}

/// Sequential reference implementation of `exterior_tail_2d` (verbatim pre-Win-28 logic).
fn sequential_exterior_tail_2d_ref(graph: &FactorGraph, lo: [f64; 2], hi: [f64; 2]) -> Option<f64> {
    const SLAB_DOUBLINGS: u32 = 14;
    let slab_axis = |a: f64, b: f64| -> (Vec<(i32, Interval)>, f64, f64) {
        let w = ((b - a) * 0.25).max(0.25);
        let mut parts = Vec::with_capacity(2 * (SLAB_DOUBLINGS as usize) + 1);
        let mut prev_l = a;
        let mut prev_r = b;
        for k in 1..=SLAB_DOUBLINGS {
            let step = w * f64::from(1_u32 << (k - 1));
            let next_l = prev_l - step;
            let next_r = prev_r + step;
            let ki = i32::try_from(k).unwrap();
            parts.push((
                -ki,
                Interval {
                    lo: next_l,
                    hi: prev_l,
                },
            ));
            parts.push((
                ki,
                Interval {
                    lo: prev_r,
                    hi: next_r,
                },
            ));
            prev_l = next_l;
            prev_r = next_r;
        }
        parts.push((0, Interval { lo: a, hi: b }));
        (parts, prev_l, prev_r)
    };
    let width_ln = |a: f64, b: f64| -> Option<Interval> {
        let w_iv = Interval::point(b) - Interval::point(a);
        if !(w_iv.lo > 0.0 && w_iv.hi.is_finite()) {
            return None;
        }
        let ln_w = w_iv.ln();
        (ln_w.lo.is_finite() && ln_w.hi.is_finite()).then_some(ln_w)
    };
    let ray_rate = |box_iv: &[Interval], axis: usize, right: bool| -> Option<f64> {
        let jet = graph.eval_box_axis_jet(box_iv, axis).ok()?;
        let rate = if right { -jet.d.hi } else { jet.d.lo };
        (rate.is_finite() && rate > 0.0).then_some(rate)
    };

    let (parts0, r_lo0, r_hi0) = slab_axis(lo[0], hi[0]);
    let (parts1, r_lo1, r_hi1) = slab_axis(lo[1], hi[1]);
    let mut log_terms = Vec::with_capacity(parts0.len() * parts1.len() + 8);
    for &(i0, iv0) in &parts0 {
        for &(i1, iv1) in &parts1 {
            if i0 == 0 && i1 == 0 {
                continue;
            }
            let log_iv = graph.eval_interval_enclosure(&[iv0, iv1]).ok()?;
            if log_iv.hi.is_nan() || log_iv.hi == f64::INFINITY {
                return None;
            }
            if log_iv.hi == f64::NEG_INFINITY {
                continue;
            }
            let ln_w0 = width_ln(iv0.lo, iv0.hi)?;
            let ln_w1 = width_ln(iv1.lo, iv1.hi)?;
            log_terms.push(Interval::point(log_iv.hi) + ln_w0 + ln_w1);
        }
    }
    let core0 = Interval {
        lo: r_lo0,
        hi: r_hi0,
    };
    let core1 = Interval {
        lo: r_lo1,
        hi: r_hi1,
    };
    let ln_w0 = width_ln(r_lo0, r_hi0)?;
    let ln_w1 = width_ln(r_lo1, r_hi1)?;
    let strips = [
        (
            0usize,
            true,
            Interval::new(r_hi0, f64::INFINITY).ok()?,
            core1,
            Interval::point(r_hi0),
            core1,
            ln_w1,
        ),
        (
            0usize,
            false,
            Interval::new(f64::NEG_INFINITY, r_lo0).ok()?,
            core1,
            Interval::point(r_lo0),
            core1,
            ln_w1,
        ),
        (
            1usize,
            true,
            core0,
            Interval::new(r_hi1, f64::INFINITY).ok()?,
            core0,
            Interval::point(r_hi1),
            ln_w0,
        ),
        (
            1usize,
            false,
            core0,
            Interval::new(f64::NEG_INFINITY, r_lo1).ok()?,
            core0,
            Interval::point(r_lo1),
            ln_w0,
        ),
    ];
    for &(axis, right, iv0, iv1, b0, b1, ln_width) in &strips {
        let alpha = ray_rate(&[iv0, iv1], axis, right)?;
        let b_iv = graph.eval_interval_enclosure(&[b0, b1]).ok()?;
        if b_iv.hi.is_nan() || b_iv.hi == f64::INFINITY {
            return None;
        }
        if b_iv.hi != f64::NEG_INFINITY {
            log_terms.push(Interval::point(b_iv.hi) + ln_width - Interval::point(alpha).ln());
        }
    }
    for right0 in [false, true] {
        let iv0 = if right0 {
            Interval::new(r_hi0, f64::INFINITY).ok()?
        } else {
            Interval::new(f64::NEG_INFINITY, r_lo0).ok()?
        };
        let p0 = if right0 { r_hi0 } else { r_lo0 };
        for right1 in [false, true] {
            let iv1 = if right1 {
                Interval::new(r_hi1, f64::INFINITY).ok()?
            } else {
                Interval::new(f64::NEG_INFINITY, r_lo1).ok()?
            };
            let p1 = if right1 { r_hi1 } else { r_lo1 };
            let a0 = ray_rate(&[iv0, iv1], 0, right0)?;
            let a1 = ray_rate(&[iv0, iv1], 1, right1)?;
            let b_iv = graph
                .eval_interval_enclosure(&[Interval::point(p0), Interval::point(p1)])
                .ok()?;
            if b_iv.hi.is_nan() || b_iv.hi == f64::INFINITY {
                return None;
            }
            if b_iv.hi != f64::NEG_INFINITY {
                log_terms.push(
                    Interval::point(b_iv.hi) - Interval::point(a0).ln() - Interval::point(a1).ln(),
                );
            }
        }
    }
    if log_terms.is_empty() {
        return Some(0.0);
    }
    let total_log = Interval::logsumexp(&log_terms);
    if total_log.hi.is_nan() || total_log.hi == f64::INFINITY {
        return None;
    }
    let mass = total_log.exp().hi;
    (mass.is_finite() && mass >= 0.0).then_some(mass)
}

#[test]
fn back_sample_bit_exact_parity_across_sizes_and_dims() {
    for &d_elim in &[1usize, 4, 16] {
        let g = build_ar1_gaussian_graph(d_elim);
        let plan = compile(&g, &PlannerConfig::default()).unwrap();
        assert_eq!(plan.reduced().dim(), 1);
        let bs = plan.back_sampler();

        for &n_draws in &[0usize, 1, 7, 128] {
            let draws: Vec<Vec<f64>> = (0..n_draws)
                .map(|i| vec![-0.4 + 0.013 * (i as f64)])
                .collect();
            let seed = 0x5EED_0028 + (d_elim as u64) * 1000 + n_draws as u64;

            // Sequential reference
            let expected: Vec<Vec<f64>> = draws
                .iter()
                .enumerate()
                .map(|(i, th)| {
                    let mut rng = sampling::stream(
                        seed,
                        PhaseDomain::Production,
                        i as u64,
                        StreamTag::BackSample,
                        0,
                    );
                    bs.sample(th, &[], &mut rng).unwrap().0
                })
                .collect();

            // Production parallel back_sample
            let mut res = VNextResult {
                route: Route::Tce,
                route_reason: "parity".into(),
                param_names: plan.reduced().coord_names(),
                draws,
                discrete_draws: Vec::new(),
                full_draws: Vec::new(),
                full_discrete_draws: Vec::new(),
                mean: Vec::new(),
                sd: Vec::new(),
                claims: Vec::new(),
                diagnostics: RunDiagnostics::default(),
            };
            back_sample(&plan, &mut res, seed).unwrap();
            assert_eq!(res.full_draws.len(), expected.len());
            for (row_idx, (got, want)) in res.full_draws.iter().zip(&expected).enumerate() {
                assert_eq!(got.len(), want.len());
                for (c, (&a, &b)) in got.iter().zip(want).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "back_sample bit mismatch at d_elim={d_elim}, N={n_draws}, row={row_idx}, coord={c}: {a} vs {b}"
                    );
                }
            }
        }
    }

    // Bad condition: wrong reduced draw dimension surfaces cleanly as Err.
    let g = build_ar1_gaussian_graph(4);
    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let mut bad = VNextResult {
        route: Route::Tce,
        route_reason: "bad".into(),
        param_names: plan.reduced().coord_names(),
        draws: vec![vec![0.1, 0.2]], // reduced dim is 1, not 2
        discrete_draws: Vec::new(),
        full_draws: Vec::new(),
        full_discrete_draws: Vec::new(),
        mean: Vec::new(),
        sd: Vec::new(),
        claims: Vec::new(),
        diagnostics: RunDiagnostics::default(),
    };
    assert!(back_sample(&plan, &mut bad, 7).is_err());
}

#[test]
fn exterior_tail_2d_bit_exact_parity_and_bad_conditions() {
    let boxes: [([f64; 2], [f64; 2]); 4] = [
        ([-3.0, -3.0], [3.0, 3.0]),
        ([-1.5, -4.0], [5.0, 2.0]),
        ([-0.2, 0.5], [0.4, 2.5]),
        ([-8.0, -0.5], [1.0, 7.5]),
    ];

    for &n_obs in &[1usize, 5, 25] {
        let g = Arc::new(build_2d_logistic_graph(n_obs));
        let enc = IrEnclosureTarget::new(Arc::clone(&g));
        for &(lo, hi) in &boxes {
            let got = enc.exterior_tail_upper_bound(&lo, &hi);
            let want = sequential_exterior_tail_2d_ref(&g, lo, hi);
            match (got, want) {
                (Some(a), Some(b)) => {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "exterior_tail_2d bit mismatch for N={n_obs}, box={lo:?}..{hi:?}: {a:e} vs {b:e} (diff={:e})",
                        (a - b).abs()
                    );
                    assert_eq!(a - b, 0.0);
                }
                (None, None) => {}
                (g_val, w_val) => panic!(
                    "exterior_tail_2d option mismatch for N={n_obs}, box={lo:?}..{hi:?}: {g_val:?} vs {w_val:?}"
                ),
            }
        }

        // Bad conditions: inverted, equal, NaN, and infinite bounds return None.
        assert_eq!(
            enc.exterior_tail_upper_bound(&[2.0, -1.0], &[1.0, 1.0]),
            None
        );
        assert_eq!(
            enc.exterior_tail_upper_bound(&[1.0, -1.0], &[1.0, 1.0]),
            None
        );
        assert_eq!(
            enc.exterior_tail_upper_bound(&[f64::NAN, -1.0], &[1.0, 1.0]),
            None
        );
        assert_eq!(
            enc.exterior_tail_upper_bound(&[f64::NEG_INFINITY, -1.0], &[1.0, 1.0]),
            None
        );
    }
}

#[test]
fn t1_admission_cache_parity_accepted_and_rejected() {
    let hw = HardwareProfile::multicore(1e-5, 2, 16, 1 << 16);

    // 1. Accepted T1 FullSpace 2D model: deterministic outcome matches dispatch route.
    let g2 = build_2d_logistic_graph(1);
    let input2 = ModelInput::from_graph(&g2, 256 << 20).unwrap();
    let c_full = UserContract {
        target_tier: RequestedTier::T1,
        certified_scope: CertifiedScope::FullSpace,
        epsilon: 0.25,
        budget_evals: 2_000,
        seed: 42,
        ..UserContract::default()
    };
    let dec = dispatch(&input2, &hw, &c_full);
    assert_eq!(dec.route, Route::CertifiedCore);
    let out1 = infer(&input2, &hw, &c_full).unwrap();
    let out2 = infer(&input2, &hw, &c_full).unwrap();
    assert!(out1.is_completed());
    assert!(out2.is_completed());
    let r1 = out1.result();
    let r2 = out2.result();
    assert_eq!(r1.route, Route::CertifiedCore);
    assert_eq!(r1.draws.len(), r2.draws.len());
    let ev1 = r1.claim(ClaimKind::EvidenceBounds).expect("T1 bounds");
    let ev2 = r2.claim(ClaimKind::EvidenceBounds).expect("T1 bounds");
    assert_eq!(ev1.value.to_bits(), ev2.value.to_bits());
    assert_eq!(ev1.interval, ev2.interval);

    // 2. Rejected FullSpace T1 on 3D graph (no 3D exterior tail ceiling): falls back to TCE
    // and preserves exact unresolved T1 claim reasons from cached `t1_admission`.
    let mut g3 = FactorGraph::new();
    let x = g3.add_block("x", VarType::Continuous, &[3], false).unwrap();
    for j in 0..3 {
        g3.add_factor(format!("p[{j}]"), FactorKind::StdNormal, &[g3.var(x, j)])
            .unwrap();
    }
    // Add one non-Gaussian factor so the planner keeps all 3 coordinates (no elimination).
    g3.add_factor(
        "lik",
        FactorKind::BernoulliLogit { y: true },
        &[g3.var(x, 0) + g3.var(x, 1) + g3.var(x, 2)],
    )
    .unwrap();
    let input3 = ModelInput::from_graph(&g3, 256 << 20).unwrap();
    let c_rej = UserContract {
        target_tier: RequestedTier::T1,
        certified_scope: CertifiedScope::FullSpace,
        epsilon: 0.3,
        budget_evals: 400,
        seed: 19,
        ..UserContract::default()
    };
    let dec3 = dispatch(&input3, &hw, &c_rej);
    assert_eq!(dec3.route, Route::Tce);
    let out3 = infer(&input3, &hw, &c_rej).unwrap();
    assert!(!out3.is_completed());
    if let numenomics_vnext::InferenceOutcome::Incomplete(inc) = out3 {
        let ev_un = inc
            .unresolved_claims
            .iter()
            .find(|u| u.kind == ClaimKind::EvidenceBounds)
            .expect("unresolved EvidenceBounds");
        let tv_un = inc
            .unresolved_claims
            .iter()
            .find(|u| u.kind == ClaimKind::TvBound(TvSubject::ReturnedDraws))
            .expect("unresolved ReturnedDraws TV");
        assert!(
            ev_un.reason.contains("exterior tail ceiling"),
            "unexpected reason: {}",
            ev_un.reason
        );
        assert_eq!(ev_un.reason, tv_un.reason);
    } else {
        panic!("expected Incomplete outcome for rejected 3D FullSpace T1");
    }
}

#[test]
fn symmetry_reflected_leapfrog_fused_parity_eval_counts_and_reversibility() {
    // Test all three group kinds with active boundary reflections AND non-uniform raw inv_mass!
    let cases = [
        (SymmetryKind::SignFlipBlocks, 8usize, 2usize, 4usize),
        (SymmetryKind::PermutationBlocks, 8usize, 2usize, 4usize),
        (SymmetryKind::Hyperoctahedral, 12usize, 3usize, 4usize),
    ];

    for (kind, d, block_dim, n_blocks) in cases {
        let group = SymmetryGroup::new(d, block_dim, n_blocks, kind).unwrap();
        let raw_inv_mass: Vec<f64> = (0..d).map(|i| 0.7 + 0.17 * ((i % 5) as f64)).collect();
        // Start close to chamber walls with opposing per-block momenta so BOTH
        // sign-flip walls and block-permutation walls fire actively!
        let q0_raw: Vec<f64> = (0..d)
            .map(|i| 0.08 + 0.04 * (i as f64) + 0.02 * ((i % 3) as f64))
            .collect();
        let (q0, _) = group.canonicalize(&q0_raw).unwrap();
        let p0: Vec<f64> = (0..d)
            .map(|i| {
                let blk = i / block_dim;
                if blk % 2 == 0 { 1.45 } else { -1.35 }
            })
            .collect();
        let eps = 0.07;

        // Verify that reflections ACTUALLY fire during the trajectory (not a vacuous no-wall test).
        let mut saw_reflection = false;
        {
            let inv_m = group.invariant_inv_mass(&raw_inv_mass).unwrap();
            let evals_chk = Arc::new(AtomicU64::new(0));
            let tgt_chk = ring_target_counted(d, block_dim, n_blocks, &evals_chk);
            let folded_chk = FoldedDomainTarget::new(&tgt_chk, &group);
            let mut q = q0.clone();
            let mut p = p0.clone();
            let mut grad = vec![0.0; d];
            for _ in 0..16 {
                folded_chk.log_density_grad(&q, &mut grad);
                let p_half: Vec<f64> = p
                    .iter()
                    .zip(&grad)
                    .map(|(&pi, &gi)| pi + 0.5 * eps * gi)
                    .collect();
                let q_drift: Vec<f64> = q
                    .iter()
                    .zip(&p_half)
                    .zip(&inv_m)
                    .map(|((&qi, &ph), &m)| qi + eps * m * ph)
                    .collect();
                if !group.is_canonical(&q_drift).unwrap() {
                    saw_reflection = true;
                }
                let (q2, p2) =
                    reflected_leapfrog_step_metric(&group, &tgt_chk, &q, &p, eps, &raw_inv_mass)
                        .unwrap();
                q = q2;
                p = p2;
            }
        }
        assert!(
            saw_reflection,
            "test setup for {kind:?} must trigger active wall reflections!"
        );

        for &n_steps in &[0usize, 1, 2, 7, 16] {
            // Unfused reference (`2L + 1` evals for L >= 1, `1` for L = 0)
            let evals_ref = Arc::new(AtomicU64::new(0));
            let tgt_ref = ring_target_counted(d, block_dim, n_blocks, &evals_ref);
            let folded_ref = FoldedDomainTarget::new(&tgt_ref, &group);
            let mut q_ref = q0.clone();
            let mut p_ref = p0.clone();
            for _ in 0..n_steps {
                let (q2, p2) = reflected_leapfrog_step_metric(
                    &group,
                    &tgt_ref,
                    &q_ref,
                    &p_ref,
                    eps,
                    &raw_inv_mass,
                )
                .unwrap();
                q_ref = q2;
                p_ref = p2;
            }
            let lp_ref = folded_ref.log_density(&q_ref);
            let n_evals_ref = evals_ref.load(Ordering::Relaxed);
            assert_eq!(n_evals_ref, (2 * n_steps + 1) as u64);

            // Fused trajectory (`L + 1` evals!)
            let evals_fused = Arc::new(AtomicU64::new(0));
            let tgt_fused = ring_target_counted(d, block_dim, n_blocks, &evals_fused);
            let (q_f, p_f, lp_f) = reflected_leapfrog_trajectory_metric(
                &group,
                &tgt_fused,
                &q0,
                &p0,
                eps,
                &raw_inv_mass,
                n_steps,
            )
            .unwrap();
            let n_evals_fused = evals_fused.load(Ordering::Relaxed);
            assert_eq!(
                n_evals_fused,
                (n_steps + 1) as u64,
                "{kind:?} L={n_steps}: expected L+1 evals, got {n_evals_fused}"
            );
            assert!(group.is_canonical(&q_f).unwrap());

            // < 1e-13 parity on q, p, and lp!
            for j in 0..d {
                let dq = (q_f[j] - q_ref[j]).abs();
                let dp = (p_f[j] - p_ref[j]).abs();
                assert!(
                    dq < 1e-13,
                    "{kind:?} L={n_steps} coord {j}: |dq| = {dq:e} ({} vs {})",
                    q_f[j],
                    q_ref[j]
                );
                assert!(
                    dp < 1e-13,
                    "{kind:?} L={n_steps} coord {j}: |dp| = {dp:e} ({} vs {})",
                    p_f[j],
                    p_ref[j]
                );
            }
            assert!(
                (lp_f - lp_ref).abs() < 1e-13 * (1.0 + lp_ref.abs()),
                "{kind:?} L={n_steps}: |dlp| = {:e}",
                (lp_f - lp_ref).abs()
            );

            // Multi-step symplectic reversibility: rev ∘ fused(L) ∘ rev ∘ fused(L) = id!
            if n_steps >= 1 {
                let rev_p: Vec<f64> = p_f.iter().map(|v| -v).collect();
                let (q_back, p_back, _) = reflected_leapfrog_trajectory_metric(
                    &group,
                    &tgt_fused,
                    &q_f,
                    &rev_p,
                    eps,
                    &raw_inv_mass,
                    n_steps,
                )
                .unwrap();
                for j in 0..d {
                    assert!(
                        (q_back[j] - q0[j]).abs() < 1e-12,
                        "{kind:?} L={n_steps} reversibility q[{j}]: {} vs {}",
                        q_back[j],
                        q0[j]
                    );
                    assert!(
                        (-p_back[j] - p0[j]).abs() < 1e-12,
                        "{kind:?} L={n_steps} reversibility p[{j}]: {} vs {}",
                        -p_back[j],
                        p0[j]
                    );
                }
            }
        }
    }
}

#[test]
fn symmetry_canonicalize_idempotence_and_fast_path_edge_cases() {
    for kind in [
        SymmetryKind::SignFlipBlocks,
        SymmetryKind::PermutationBlocks,
        SymmetryKind::Hyperoctahedral,
    ] {
        // 3 blocks of dim 2 + 1 remainder coordinate = dim 7
        let group = SymmetryGroup::new(7, 2, 3, kind).unwrap();
        let points = [
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0],  // all-zero blocks
            vec![-0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 1.0], // negative zeros
            vec![0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 2.0],  // first-coord zero, second nonzero
            vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, -3.0],  // tied blocks
            vec![-2.0, 3.0, 1.0, -4.0, -0.5, 0.25, 9.0], // generic non-canonical
            vec![0.5, -0.25, 1.0, -4.0, 2.0, -3.0, 9.0], // already canonical
        ];
        let evals = Arc::new(AtomicU64::new(0));
        let inner = ring_target_counted(7, 2, 3, &evals);
        let chamber = FundamentalDomainTarget::new(&inner, &group);
        let folded = FoldedDomainTarget::new(&inner, &group);

        for pt in &points {
            let (canon, g) = group.canonicalize(pt).unwrap();
            let (canon2, g2) = group.canonicalize(&canon).unwrap();
            assert_eq!(
                canon, canon2,
                "canonicalize must be idempotent for {kind:?}"
            );
            assert!(g2.is_identity());
            assert!(group.is_canonical(&canon).unwrap());

            // Fast `is_canonical` matches `canonicalize` identity check exactly.
            let is_c = group.is_canonical(pt).unwrap();
            assert_eq!(is_c, g.is_identity() && canon == *pt);

            // Chamber & folded density/grad match exact definition on both `pt` and `canon`.
            let lp_c = chamber.log_density(&canon);
            let lp_f = folded.log_density(&canon);
            assert_eq!(lp_c.to_bits(), lp_f.to_bits());
            let mut g_c = vec![0.0; 7];
            let mut g_f = vec![0.0; 7];
            assert_eq!(
                chamber.log_density_grad(&canon, &mut g_c).to_bits(),
                folded.log_density_grad(&canon, &mut g_f).to_bits()
            );
            assert_eq!(g_c, g_f);
        }

        // Bad conditions: NaN and wrong dimension.
        assert!(matches!(
            group.is_canonical(&[0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]),
            Err(SymmetryError::NanCoordinate(1))
        ));
        assert!(matches!(
            group.is_canonical(&[0.0; 6]),
            Err(SymmetryError::Dimension {
                expected: 7,
                actual: 6
            })
        ));
    }
}

#[test]
fn pushforward_uniform_group_bit_exact_parity() {
    for kind in [
        SymmetryKind::SignFlipBlocks,
        SymmetryKind::PermutationBlocks,
        SymmetryKind::Hyperoctahedral,
    ] {
        // 4 blocks of length 3 + 2 remainder coordinates = dim 14
        let group = SymmetryGroup::new(14, 3, 4, kind).unwrap();
        for &n in &[0usize, 1, 7, 256] {
            let draws_in_f: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    let raw: Vec<f64> = (0..14)
                        .map(|j| ((i * 17 + j * 31) as f64 * 0.13).sin())
                        .collect();
                    group.canonicalize(&raw).unwrap().0
                })
                .collect();
            let seed = 0x1234_5678 + n as u64;

            // Sequential reference
            let mut seq_out = Vec::with_capacity(n);
            for (i, x) in draws_in_f.iter().enumerate() {
                let mut rng = sampling::stream(
                    seed,
                    PhaseDomain::Production,
                    i as u64,
                    StreamTag::Kernel,
                    0,
                );
                let g = group.random_element(&mut rng);
                seq_out.push(group.apply(x, &g).unwrap());
            }

            // Parallel pushforward_uniform_group
            let par_out = group.pushforward_uniform_group(&draws_in_f, seed).unwrap();
            assert_eq!(par_out.len(), seq_out.len());
            for (i, (a, b)) in par_out.iter().zip(&seq_out).enumerate() {
                assert_eq!(a.len(), b.len());
                for (j, (&va, &vb)) in a.iter().zip(b).enumerate() {
                    assert_eq!(
                        va.to_bits(),
                        vb.to_bits(),
                        "pushforward bit mismatch ({kind:?}, N={n}, row={i}, col={j}): {va} vs {vb}"
                    );
                }
            }
        }

        // Bad conditions: NaN or wrong dimension in one draw surfaces as Err.
        let mut bad_nan = vec![vec![0.1; 14]; 5];
        bad_nan[3][4] = f64::NAN;
        assert!(matches!(
            group.pushforward_uniform_group(&bad_nan, 1),
            Err(SymmetryError::NanCoordinate(4))
        ));
        let bad_dim = vec![vec![0.1; 14], vec![0.1; 10]];
        assert!(matches!(
            group.pushforward_uniform_group(&bad_dim, 1),
            Err(SymmetryError::Dimension {
                expected: 14,
                actual: 10
            })
        ));
    }
}

#[test]
#[ignore = "manual release benchmark"]
fn bench_win28_after() {
    // 1. back_sample: 4,000 draws on hoisted AR(1) Gaussian at d_elim = 32, 64, 128
    println!("=== 1. dispatcher::back_sample (4000 draws, AR(1) Gaussian) ===");
    for &d_elim in &[32usize, 64, 128] {
        let g = build_ar1_gaussian_graph(d_elim);
        let plan = compile(&g, &PlannerConfig::default()).unwrap();
        assert_eq!(plan.reduced().dim(), 1);
        let draws: Vec<Vec<f64>> = (0..4_000i32)
            .map(|i| vec![-0.3 + 0.0002 * f64::from(i)])
            .collect();
        let mut res = VNextResult {
            route: Route::Tce,
            route_reason: "bench".into(),
            param_names: plan.reduced().coord_names(),
            draws,
            discrete_draws: Vec::new(),
            full_draws: Vec::new(),
            full_discrete_draws: Vec::new(),
            mean: Vec::new(),
            sd: Vec::new(),
            claims: Vec::new(),
            diagnostics: RunDiagnostics::default(),
        };
        let t0 = Instant::now();
        back_sample(&plan, &mut res, 42).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "back_sample d_elim={d_elim:3}: {ms:8.2} ms (rows={}, full_dim={}, checksum={:.6})",
            res.full_draws.len(),
            res.full_draws[0].len(),
            res.full_draws[0][0] + res.full_draws[3999][d_elim]
        );
    }

    // 2. exterior_tail_2d: N = 200, 500, 2000 + dispatch -> infer T1
    println!("=== 2. dispatcher::exterior_tail_2d & T1 infer ===");
    for &n_obs in &[200usize, 500, 2000] {
        let g = Arc::new(build_2d_logistic_graph(n_obs));
        let enc = IrEnclosureTarget::new(Arc::clone(&g));
        let t0 = Instant::now();
        let u = enc
            .exterior_tail_upper_bound(&[-3.0, -3.0], &[3.0, 3.0])
            .expect("2D exterior tail bound");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("exterior_tail_2d N={n_obs:4}: {ms:8.2} ms (u={u:.6e})");
    }
    {
        let g = build_2d_logistic_graph(200);
        let input = ModelInput::from_graph(&g, 256 << 20).unwrap();
        let hw = HardwareProfile::multicore(1e-5, 2, 16, 1 << 16);
        let contract = UserContract {
            target_tier: RequestedTier::T1,
            certified_scope: CertifiedScope::FullSpace,
            epsilon: 0.25,
            budget_evals: 2_000,
            seed: 42,
            ..UserContract::default()
        };
        let t_disp = Instant::now();
        let dec = dispatch(&input, &hw, &contract);
        let disp_ms = t_disp.elapsed().as_secs_f64() * 1e3;
        println!(
            "T1 N=200 (eps=0.25, B=2000) dispatch={disp_ms:7.2} ms, route={:?}",
            dec.route
        );
    }
    {
        let g = build_2d_logistic_graph(10);
        let input = ModelInput::from_graph(&g, 256 << 20).unwrap();
        let hw = HardwareProfile::multicore(1e-5, 2, 16, 1 << 16);
        let contract = UserContract {
            target_tier: RequestedTier::T1,
            certified_scope: CertifiedScope::FullSpace,
            epsilon: 0.5,
            budget_evals: 500,
            seed: 42,
            ..UserContract::default()
        };
        let t_disp = Instant::now();
        let dec = dispatch(&input, &hw, &contract);
        let disp_ms = t_disp.elapsed().as_secs_f64() * 1e3;
        let t_inf = Instant::now();
        let out = infer(&input, &hw, &contract).unwrap();
        let inf_ms = t_inf.elapsed().as_secs_f64() * 1e3;
        println!(
            "T1 N=10 (eps=0.5, B=500) dispatch={disp_ms:7.2} ms, infer={inf_ms:7.2} ms, route={:?}, completed={}",
            dec.route,
            out.is_completed()
        );
    }

    // 3. symmetry: fused reflected leapfrog (200 x 32 steps at d = 32, 128, 256)
    println!("=== 3. symmetry::reflected_leapfrog_trajectory_metric (200 x 32 steps) ===");
    for &d in &[32usize, 128, 256] {
        let block_dim = 4;
        let n_blocks = d / block_dim;
        let group = SymmetryGroup::hyperoctahedral(d, block_dim, n_blocks).unwrap();
        let evals = Arc::new(AtomicU64::new(0));
        let target = ring_target_counted(d, block_dim, n_blocks, &evals);
        let raw_inv_mass: Vec<f64> = (0..d).map(|i| 0.8 + 0.05 * ((i % 7) as f64)).collect();
        let inv_mass = group.invariant_inv_mass(&raw_inv_mass).unwrap();
        let q0_raw: Vec<f64> = (0..d)
            .map(|i| 0.35 + 0.35 * ((i as f64) / (d as f64)))
            .collect();
        let (q0, _) = group.canonicalize(&q0_raw).unwrap();
        let p0: Vec<f64> = (0..d)
            .map(|i| if i % 2 == 0 { 0.7 } else { -0.6 })
            .collect();
        let eps = 0.06;
        let mut checksum = 0.0;
        let t0 = Instant::now();
        for traj in 0..200usize {
            let p_init: Vec<f64> = p0
                .iter()
                .enumerate()
                .map(|(j, &v)| v + 0.01 * ((traj + j) % 5) as f64)
                .collect();
            let (q, p, lp) = reflected_leapfrog_trajectory_metric(
                &group, &target, &q0, &p_init, eps, &inv_mass, 32,
            )
            .unwrap();
            checksum += lp + q[0] + p[d - 1];
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "reflected_leapfrog d={d:3} (200x32): {ms:8.2} ms, evals={}, checksum={checksum:.6}",
            evals.load(Ordering::Relaxed)
        );
    }

    // End-to-end ReflectedChain via run_fundamental_domain_hmc
    {
        let d = 32usize;
        let group = SymmetryGroup::hyperoctahedral(d, 4, d / 4).unwrap();
        let evals = Arc::new(AtomicU64::new(0));
        let target = ring_target_counted(d, 4, d / 4, &evals);
        let mut cfg = TceConfig::new(
            UserContract {
                budget_evals: 40_000,
                seed: 7,
                ..UserContract::default()
            },
            HardwareProfile::multicore(1e-5, 2, 16, 1 << 16),
        );
        cfg.q0 = Some(Arc::new(GaussianProposal::isotropic(vec![0.5; d], 0.5)));
        let probe: Vec<f64> = (0..d).map(|i| 0.3 + 0.02 * (i as f64)).collect();
        let t0 = Instant::now();
        let out = run_fundamental_domain_hmc(&target, &group, &cfg, &probe, 7).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "run_fundamental_domain_hmc d=32 (budget 40k): {ms:8.2} ms, evals={}, draws={}",
            out.n_evals,
            out.draws.len()
        );
    }

    println!("=== 4. symmetry::pushforward_uniform_group (8000 draws) ===");
    for &d in &[32usize, 128, 256] {
        let block_dim = 4;
        let n_blocks = d / block_dim;
        let group = SymmetryGroup::hyperoctahedral(d, block_dim, n_blocks).unwrap();
        let base_raw: Vec<f64> = (0..d).map(|i| 0.1 + 0.01 * (i as f64)).collect();
        let (base, _) = group.canonicalize(&base_raw).unwrap();
        let draws_in_f: Vec<Vec<f64>> = (0..8_000).map(|_| base.clone()).collect();
        let t0 = Instant::now();
        let pushed = group.pushforward_uniform_group(&draws_in_f, 99).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "pushforward_uniform_group d={d:3} (8000 draws): {ms:8.2} ms (checksum={:.6})",
            pushed[0][0] + pushed[7999][d - 1]
        );
    }
}
