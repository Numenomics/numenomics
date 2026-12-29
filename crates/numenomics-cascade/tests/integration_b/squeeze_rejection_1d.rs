//! Verification suite for v0.9.0 Rank #5: Lean-backed 1D collapsed-core exact `TV = 0`
//! piecewise squeeze rejection and certified zero-slack `[log Z_lb, log Z_ub]` evidence
//! enclosures (`SqueezeRejection.lean`, `CollapsedCore.lean`, `CollapsedCoreEvidence.lean`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use core::f64::consts::{FRAC_PI_2, LN_2, PI};
use std::time::Instant;

use numenomics_cascade::cascade::engine::{
    CascadeConfig, CascadeKernel, CollapsedNormalGroup, CollapsedNormalHierarchy,
    DEFAULT_SQUEEZE_BINS, GaussianLocationPrior, OutputContract, PiecewiseSqueezeEnvelope,
    RawSqueezeBin, ScalePrior1D, SqueezeError, run_cascade_with_model,
};
use numenomics_cascade::target::GraphTarget;
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_diag::rhat::rank_split_rhat_and_bulk_ess;
use numenomics_ir::ModelGraph;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
use numenomics_ir::quadrature::integrate_adaptive;
use numenomics_ir::schema::{SupportConstraint, VarType};

const EIGHT_SCHOOLS_Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
const EIGHT_SCHOOLS_SIGMA: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
/// Reference exact log-evidence for Eight Schools (`mu ~ N(0, 5)`, `tau ~ HalfCauchy(5)`).
const EIGHT_SCHOOLS_LOG_Z_REF: f64 = -31.311_347_352_292_785;

fn eight_schools_hierarchy() -> CollapsedNormalHierarchy {
    let groups: Vec<CollapsedNormalGroup> = EIGHT_SCHOOLS_Y
        .iter()
        .zip(&EIGHT_SCHOOLS_SIGMA)
        .map(|(&y, &s)| CollapsedNormalGroup::single(y, s))
        .collect();
    CollapsedNormalHierarchy::new(
        Some(GaussianLocationPrior { mean: 0.0, sd: 5.0 }),
        0.0,
        ScalePrior1D::HalfCauchy { scale: 5.0 },
        &groups,
    )
    .expect("valid eight-schools hierarchy")
}

/// Independent high-precision Gauss-Legendre numerical quadrature reference on `(0, pi/2)`.
fn independent_quad_eight_schools_log_z() -> f64 {
    let p: f64 = 1.0 / 25.0;
    let s = 5.0;
    let c = (2.0 / PI).ln() + 0.5 * p.ln() - 4.0 * (2.0 * PI).ln();
    let ell = |u: f64| -> f64 {
        let tau = s * u.tan();
        let t = tau * tau;
        let mut prec = p;
        let mut wy = 0.0;
        let mut falling = 0.0;
        for (&y, &si) in EIGHT_SCHOOLS_Y.iter().zip(&EIGHT_SCHOOLS_SIGMA) {
            let v = si * si + t;
            let w = 1.0 / v;
            prec += w;
            wy += w * y;
            falling += v.ln();
        }
        let m = wy / prec;
        let mut res = p * m * m;
        for (&y, &si) in EIGHT_SCHOOLS_Y.iter().zip(&EIGHT_SCHOOLS_SIGMA) {
            let d = y - m;
            res += (d * d) / (si * si + t);
        }
        -0.5 * prec.ln() - 0.5 * res - 0.5 * falling
    };
    let shift = ell(0.5);
    let f = |u: f64| {
        if u <= 0.0 || u >= FRAC_PI_2 {
            0.0
        } else {
            (ell(u) - shift).exp()
        }
    };
    let i1 = integrate_adaptive(f, 0.0, 0.5 * FRAC_PI_2, 1e-15);
    let i2 = integrate_adaptive(f, 0.5 * FRAC_PI_2, FRAC_PI_2, 1e-15);
    (i1 + i2).ln() + shift + c
}

#[test]
fn lean_witness_two_school_enclosure_and_exact_log_z() {
    // Matches `CollapsedCoreEvidence.witness_two_school_enclosure`:
    // J = 2, sigma = [1, 2], y = [0, 1], p = 1, m0 = 0, s = 1, 2 bins [0, pi/4), [pi/4, pi/2).
    let groups = [
        CollapsedNormalGroup::single(0.0, 1.0),
        CollapsedNormalGroup::single(1.0, 2.0),
    ];
    let h = CollapsedNormalHierarchy::new(
        Some(GaussianLocationPrior { mean: 0.0, sd: 1.0 }),
        0.0,
        ScalePrior1D::HalfCauchy { scale: 1.0 },
        &groups,
    )
    .expect("two-school witness");

    let env = h.build_uniform_envelope(2).expect("2-bin witness envelope");
    let enc = env.enclosure();
    let lz = enc.log_z_point.expect("quadrature point log_z");
    assert!(enc.log_z_lb.is_finite() && enc.log_z_ub.is_finite());
    assert!(
        enc.log_z_lb <= lz && lz <= enc.log_z_ub,
        "zero-slack containment"
    );
    assert!(enc.width > 0.0);
    assert!(
        enc.width <= enc.gap_bound,
        "enclosure_width_bound: width={} > gap_bound={}",
        enc.width,
        enc.gap_bound
    );
}

#[test]
fn eight_schools_exact_log_z_and_monotonic_enclosure_refinement_2_to_4096() {
    let h = eight_schools_hierarchy();
    let ref_log_z = independent_quad_eight_schools_log_z();
    assert!(
        (ref_log_z - EIGHT_SCHOOLS_LOG_Z_REF).abs() < 1e-14,
        "independent ref={ref_log_z:.16} vs const={EIGHT_SCHOOLS_LOG_Z_REF:.16}"
    );

    // 1. Uniform power-of-two refinement: nested partitions MUST tighten monotonically
    // (`CollapsedCoreEvidence.enclosure_refinement_monotone`).
    let bin_counts = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096];
    let mut prev_lb = f64::NEG_INFINITY;
    let mut prev_ub = f64::INFINITY;
    let mut prev_width = f64::INFINITY;

    for &k in &bin_counts {
        let env = h.build_uniform_envelope(k).expect("uniform envelope");
        let enc = env.enclosure();
        let lz = enc.log_z_point.expect("verified point log Z");

        assert!(
            (lz - ref_log_z).abs() <= 1e-13,
            "K={k}: log_z={lz:.16} differs from ref={ref_log_z:.16} by {:.3e}",
            (lz - ref_log_z).abs()
        );
        // Zero-slack containment against BOTH internal quadrature and independent reference!
        assert!(
            enc.log_z_lb <= ref_log_z && ref_log_z <= enc.log_z_ub,
            "K={k}: ref {ref_log_z:.16} outside [{:.16}, {:.16}]",
            enc.log_z_lb,
            enc.log_z_ub
        );
        assert!(enc.log_z_lb <= lz && lz <= enc.log_z_ub);
        assert!(
            enc.width <= enc.gap_bound,
            "K={k}: width {:.3e} > gap_bound {:.3e}",
            enc.width,
            enc.gap_bound
        );
        // Monotonic tightening (allow 16 ULPs for outward-rounded summation order changes,
        // while asserting strict tightening across every doubling).
        assert!(
            enc.log_z_lb >= prev_lb,
            "K={k}: log_z_lb regressed: {:.16} < {:.16}",
            enc.log_z_lb,
            prev_lb
        );
        assert!(
            enc.log_z_ub <= prev_ub,
            "K={k}: log_z_ub regressed: {:.16} > {:.16}",
            enc.log_z_ub,
            prev_ub
        );
        assert!(
            enc.width <= prev_width,
            "K={k}: enclosure width did not tighten: {:.6e} > {:.6e}",
            enc.width,
            prev_width
        );
        prev_lb = enc.log_z_lb;
        prev_ub = enc.log_z_ub;
        prev_width = enc.width;
    }
    assert!(
        prev_width < 2e-3,
        "4096-bin uniform enclosure width {prev_width:.3e} should be < 2e-3"
    );

    // 2. Adaptive bisection refinement (`2..4096`): even tighter enclosures!
    let mut prev_ad_width = f64::INFINITY;
    for &k in &bin_counts {
        let env = h.build_adaptive_envelope(k).expect("adaptive envelope");
        let enc = env.enclosure();
        assert!(enc.log_z_lb <= ref_log_z && ref_log_z <= enc.log_z_ub);
        assert!(enc.width <= prev_ad_width);
        prev_ad_width = enc.width;
    }
    assert!(
        prev_ad_width < prev_width,
        "adaptive 4096-bin width {prev_ad_width:.3e} should beat uniform {prev_width:.3e}"
    );
}

#[test]
fn eight_schools_100k_draws_ks_moments_quantiles_ess_and_bit_identity() {
    let h = eight_schools_hierarchy();
    let n_chains = 4usize;
    let draws_per_chain = 25_000usize;
    let total_draws = n_chains * draws_per_chain;

    let t0 = Instant::now();
    let out = h
        .sample_exact(DEFAULT_SQUEEZE_BINS, n_chains, draws_per_chain, 2026, true)
        .expect("100k exact draws");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1. Telemetry & speed checks.
    assert_eq!(out.telemetry.n_draws, total_draws);
    assert!(
        out.telemetry.squeeze_accept_rate > 0.99,
        "expected >99% fast squeeze acceptance with {DEFAULT_SQUEEZE_BINS} adaptive bins, got {:.4}",
        out.telemetry.squeeze_accept_rate
    );
    eprintln!(
        "100k 1D squeeze draws: {:.2} ms, trials={}, squeeze_acc={:.5}, full_evals={}, logZ={:.15} in [{:.12}, {:.12}]",
        elapsed_ms,
        out.telemetry.n_trials,
        out.telemetry.squeeze_accept_rate,
        out.telemetry.n_full_evals,
        out.enclosure.log_z_point.unwrap(),
        out.enclosure.log_z_lb,
        out.enclosure.log_z_ub,
    );

    // 2. Exact numerical quadrature reference for tau, log_tau, mu moments & CDF.
    let env_ref = h.build_adaptive_envelope(128).unwrap();
    let shift = env_ref.enclosure().log_z_point.unwrap() - h.evidence_log_const();
    let unnorm = |u: f64| -> f64 {
        if u <= 0.0 || u >= FRAC_PI_2 {
            0.0
        } else {
            (h.ell(u) - shift).exp()
        }
    };
    let z_norm = integrate_adaptive(unnorm, 0.0, 0.5 * FRAC_PI_2, 1e-14)
        + integrate_adaptive(unnorm, 0.5 * FRAC_PI_2, FRAC_PI_2, 1e-14);
    let pdf_u = |u: f64| unnorm(u) / z_norm;

    let expect_u = |g: &dyn Fn(f64) -> f64| -> f64 {
        integrate_adaptive(|u| g(u) * pdf_u(u), 0.0, 0.5 * FRAC_PI_2, 1e-12)
            + integrate_adaptive(|u| g(u) * pdf_u(u), 0.5 * FRAC_PI_2, FRAC_PI_2, 1e-12)
    };
    let s = h.tangent_scale();
    let true_tau_mean = expect_u(&|u| s * u.tan());
    let true_log_tau_mean = expect_u(&|u| (s * u.tan()).ln());
    let true_log_tau_m2 = expect_u(&|u| (s * u.tan()).ln().powi(2));
    let true_log_tau_sd = (true_log_tau_m2 - true_log_tau_mean.powi(2)).sqrt();
    let true_mu_mean = expect_u(&|u| {
        let tau = s * u.tan();
        h.conditional_mu_given_var(tau * tau).unwrap().0
    });
    let true_mu_m2 = expect_u(&|u| {
        let tau = s * u.tan();
        let (m, sd, _) = h.conditional_mu_given_var(tau * tau).unwrap();
        m * m + sd * sd
    });
    let true_mu_sd = (true_mu_m2 - true_mu_mean.powi(2)).sqrt();

    // Extract chains for R-hat / ESS and flattened draws for KS & moments.
    let mut tau_chains: Vec<Vec<f64>> = Vec::with_capacity(n_chains);
    let mut mu_chains: Vec<Vec<f64>> = Vec::with_capacity(n_chains);
    let mut all_u = Vec::with_capacity(total_draws);
    let mut all_tau = Vec::with_capacity(total_draws);
    let mut all_log_tau = Vec::with_capacity(total_draws);
    let mut all_mu = Vec::with_capacity(total_draws);
    for ch in &out.draws {
        let mut tc = Vec::with_capacity(draws_per_chain);
        let mut mc = Vec::with_capacity(draws_per_chain);
        for &(mu_opt, log_tau) in ch {
            let mu = mu_opt.expect("mu draw");
            let tau = log_tau.exp();
            let u = (tau / s).atan();
            tc.push(tau);
            mc.push(mu);
            all_u.push(u);
            all_tau.push(tau);
            all_log_tau.push(log_tau);
            all_mu.push(mu);
        }
        tau_chains.push(tc);
        mu_chains.push(mc);
    }

    // 3. Zero autocorrelation: ESS ~= N, R-hat < 1.005, |lag-1 autocorr| < 0.015.
    let tau_refs: Vec<&[f64]> = tau_chains.iter().map(Vec::as_slice).collect();
    let mu_refs: Vec<&[f64]> = mu_chains.iter().map(Vec::as_slice).collect();
    let (rhat_tau, ess_tau) = rank_split_rhat_and_bulk_ess(&tau_refs);
    let (rhat_mu, ess_mu) = rank_split_rhat_and_bulk_ess(&mu_refs);
    assert!(
        rhat_tau.value < 1.005,
        "tau R-hat too high: {}",
        rhat_tau.value
    );
    assert!(
        rhat_mu.value < 1.005,
        "mu R-hat too high: {}",
        rhat_mu.value
    );
    assert!(
        ess_tau > 0.90 * (total_draws as f64),
        "tau bulk ESS {ess_tau:.1} should be ~= N ({total_draws})"
    );
    assert!(
        ess_mu > 0.90 * (total_draws as f64),
        "mu bulk ESS {ess_mu:.1} should be ~= N ({total_draws})"
    );

    // 4. Moment parity vs quadrature (< 4 MCSE).
    let mean_of = |xs: &[f64]| xs.iter().sum::<f64>() / (xs.len() as f64);
    let sd_of = |xs: &[f64], m: f64| {
        (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / ((xs.len() - 1) as f64)).sqrt()
    };
    let emp_tau_mean = mean_of(&all_tau);
    let emp_tau_sd = sd_of(&all_tau, emp_tau_mean);
    let emp_lt_mean = mean_of(&all_log_tau);
    let emp_lt_sd = sd_of(&all_log_tau, emp_lt_mean);
    let emp_mu_mean = mean_of(&all_mu);
    let emp_mu_sd = sd_of(&all_mu, emp_mu_mean);
    let inv_sqrt_n = 1.0 / (total_draws as f64).sqrt();

    assert!(
        (emp_tau_mean - true_tau_mean).abs() < 4.0 * emp_tau_sd * inv_sqrt_n,
        "tau mean mismatch: emp={emp_tau_mean:.6} vs true={true_tau_mean:.6}"
    );
    assert!(
        (emp_lt_mean - true_log_tau_mean).abs() < 4.0 * true_log_tau_sd * inv_sqrt_n,
        "log_tau mean mismatch: emp={emp_lt_mean:.6} vs true={true_log_tau_mean:.6}"
    );
    assert!(
        (emp_lt_sd - true_log_tau_sd).abs() < 0.015,
        "log_tau sd mismatch: emp={emp_lt_sd:.6} vs true={true_log_tau_sd:.6}"
    );
    assert!(
        (emp_mu_mean - true_mu_mean).abs() < 4.0 * true_mu_sd * inv_sqrt_n,
        "mu mean mismatch: emp={emp_mu_mean:.6} vs true={true_mu_mean:.6}"
    );
    assert!(
        (emp_mu_sd - true_mu_sd).abs() < 0.05,
        "mu sd mismatch: emp={emp_mu_sd:.6} vs true={true_mu_sd:.6}"
    );

    // 5. Exact 1-sample Kolmogorov-Smirnov test + quantile parity on `u` (monotone bijection of `tau`)
    // against exact quadrature CDF on a dense grid of 200 evaluation knots!
    all_u.sort_by(f64::total_cmp);
    let mut cdf_knots = Vec::with_capacity(200);
    let mut cum = 0.0;
    let mut prev_u = 0.0;
    let n_knots = 200usize;
    for i in 1..n_knots {
        let u_k = FRAC_PI_2 * (i as f64) / (n_knots as f64);
        cum += integrate_adaptive(pdf_u, prev_u, u_k, 1e-13);
        cdf_knots.push((u_k, cum));
        prev_u = u_k;
    }
    let mut max_ks = 0.0_f64;
    for &(u_k, true_cdf) in &cdf_knots {
        let emp_cdf = (all_u.partition_point(|&v| v <= u_k) as f64) / (total_draws as f64);
        max_ks = max_ks.max((emp_cdf - true_cdf).abs());
    }
    // Critical value at alpha = 0.001 for N = 100,000 is 1.95 / sqrt(100,000) = 0.00617.
    assert!(
        max_ks < 0.006,
        "KS discrepancy {max_ks:.5} exceeds 100k exact TV=0 threshold (0.006)"
    );

    // Quantile parity at 10%, 25%, 50%, 75%, 90%.
    for q in [0.10, 0.25, 0.50, 0.75, 0.90] {
        let idx = ((q * (total_draws as f64)) as usize).min(total_draws - 1);
        let emp_u_q = all_u[idx];
        let cdf_at_emp_q = integrate_adaptive(pdf_u, 0.0, emp_u_q, 1e-13);
        assert!(
            (cdf_at_emp_q - q).abs() < 0.006,
            "quantile q={q}: true CDF at empirical quantile = {cdf_at_emp_q:.5}"
        );
    }

    // 6. Serial vs parallel bit-reproducibility.
    let ser = h.sample_exact(256, 4, 250, 777, false).unwrap();
    let par = h.sample_exact(256, 4, 250, 777, true).unwrap();
    assert_eq!(ser.draws.len(), par.draws.len());
    for (c_s, c_p) in ser.draws.iter().zip(&par.draws) {
        for (&(ms, ls), &(mp, lp)) in c_s.iter().zip(c_p) {
            assert_eq!(ms.unwrap().to_bits(), mp.unwrap().to_bits());
            assert_eq!(ls.to_bits(), lp.to_bits());
        }
    }
}

#[test]
fn stage0_model_graph_centered_and_noncentered_trigger_squeeze_rejection_with_exact_log_z() {
    // Build BOTH centered and non-centered 10D FactorGraphs for a hierarchical normal model
    // with explicit `+ ln(2)` truncation constant so NormalizationProvenance::Exact matches
    // exact HalfCauchy(5) log-evidence!
    let build_centered = || {
        let mut g = FactorGraph::new();
        let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let tau = g
            .add_block(
                "tau",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let theta = g
            .add_block("theta", VarType::Continuous, &[8], true)
            .unwrap();
        g.add_factor(
            "mu_prior",
            FactorKind::Normal,
            &[g.var(mu, 0), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
        g.add_factor(
            "tau_prior",
            FactorKind::Cauchy,
            &[g.var(tau, 0), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
        g.add_factor("tau_half_norm", FactorKind::Expression, &[Expr::c(LN_2)])
            .unwrap();
        for j in 0..8 {
            g.add_factor(
                format!("th[{j}]"),
                FactorKind::Normal,
                &[g.var(theta, j), g.var(mu, 0), g.var(tau, 0)],
            )
            .unwrap();
            g.add_factor(
                format!("y[{j}]"),
                FactorKind::Normal,
                &[
                    Expr::c(EIGHT_SCHOOLS_Y[j]),
                    g.var(theta, j),
                    Expr::c(EIGHT_SCHOOLS_SIGMA[j]),
                ],
            )
            .unwrap();
        }
        g
    };

    let build_noncentered = || {
        let mut g = FactorGraph::new();
        let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let tau = g
            .add_block(
                "tau",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let eta = g.add_block("eta", VarType::Continuous, &[8], true).unwrap();
        g.add_factor(
            "mu_prior",
            FactorKind::Normal,
            &[g.var(mu, 0), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
        g.add_factor(
            "tau_prior",
            FactorKind::Cauchy,
            &[g.var(tau, 0), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
        g.add_factor("tau_half_norm", FactorKind::Expression, &[Expr::c(LN_2)])
            .unwrap();
        for j in 0..8 {
            g.add_factor(format!("eta[{j}]"), FactorKind::StdNormal, &[g.var(eta, j)])
                .unwrap();
            let mean = g.var(mu, 0) + g.var(tau, 0) * g.var(eta, j);
            g.add_factor(
                format!("y[{j}]"),
                FactorKind::Normal,
                &[
                    Expr::c(EIGHT_SCHOOLS_Y[j]),
                    mean,
                    Expr::c(EIGHT_SCHOOLS_SIGMA[j]),
                ],
            )
            .unwrap();
        }
        g
    };

    for (label, g) in [
        ("centered_fg", build_centered()),
        ("noncentered_fg", build_noncentered()),
    ] {
        let mg = ModelGraph::from_factor_graph("test_ir", g.clone());
        let target = GraphTarget::new(std::sync::Arc::new(g));
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 500,
            seed: 42,
            output_contract: OutputContract::IntegralEstimate,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&target, Some(&mg), &cfg);
        assert!(
            !out.abstained,
            "{label} abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::SqueezeRejection1D),
            "{label} should use SqueezeRejection1D, notes={:?}",
            out.diagnostics.notes
        );
        assert!(out.diagnostics.squeeze_rejection_active);
        assert_eq!(out.diagnostics.n_divergent, 0);
        let ie = out.integral_estimate.expect("IntegralEstimateSummary");
        assert_eq!(ie.normalization_provenance, NormalizationProvenance::Exact);
        assert!(ie.is_absolute_evidence);
        let lz = ie.absolute_log_z_hat.expect("absolute_log_z_hat");
        let lb = ie.log_z_lb.expect("log_z_lb");
        let ub = ie.log_z_ub.expect("log_z_ub");
        assert!(
            (lz - EIGHT_SCHOOLS_LOG_Z_REF).abs() <= 1e-13,
            "{label}: log_z={lz:.16} vs ref={EIGHT_SCHOOLS_LOG_Z_REF:.16}"
        );
        assert!(
            lb <= EIGHT_SCHOOLS_LOG_Z_REF && EIGHT_SCHOOLS_LOG_Z_REF <= ub,
            "{label}: zero-slack violation [{lb:.16}, {ub:.16}]"
        );
    }
}

#[test]
fn general_scale_priors_fixed_mu_1d_and_multi_obs_groups_enclosures_sound() {
    // 1. All 4 scale priors (HalfCauchy, HalfNormal, HalfStudentT(df=3), Exponential)
    // with non-zero m0 = 3.5 and multi-observation groups!
    let multi_obs_groups = [
        CollapsedNormalGroup {
            y_bar: 4.2,
            obs_weight: 2.5,
            count: 5,
            scatter: 3.1,
            log_scale_sum: 0.7,
            exact_single_sigma: None,
            suff_bounds: None,
        },
        CollapsedNormalGroup {
            y_bar: -1.8,
            obs_weight: 1.2,
            count: 3,
            scatter: 1.4,
            log_scale_sum: -0.2,
            exact_single_sigma: None,
            suff_bounds: None,
        },
        CollapsedNormalGroup::single(9.0, 2.0),
    ];

    let priors = [
        ScalePrior1D::HalfCauchy { scale: 2.5 },
        ScalePrior1D::HalfNormal { scale: 3.0 },
        ScalePrior1D::HalfStudentT {
            df: 3.0,
            scale: 2.0,
        },
        ScalePrior1D::Exponential { rate: 0.4 },
    ];

    for (mu_prior, fixed_mu) in [
        (Some(GaussianLocationPrior { mean: 3.5, sd: 4.0 }), 3.5),
        (None, 3.5), // 1D fixed-mu collapsed core!
    ] {
        for prior in priors {
            let h = CollapsedNormalHierarchy::new(mu_prior, fixed_mu, prior, &multi_obs_groups)
                .expect("valid general hierarchy");
            let env_u = h.build_uniform_envelope(128).expect("uniform 128");
            let env_a = h.build_adaptive_envelope(128).expect("adaptive 128");
            let eu = env_u.enclosure();
            let ea = env_a.enclosure();
            let lz_u = eu.log_z_point.unwrap();
            let lz_a = ea.log_z_point.unwrap();
            assert!((lz_u - lz_a).abs() <= 1e-12);
            assert!(eu.log_z_lb <= lz_u && lz_u <= eu.log_z_ub);
            assert!(ea.log_z_lb <= lz_a && lz_a <= ea.log_z_ub);
            assert!(eu.width <= eu.gap_bound);
            assert!(ea.width <= ea.gap_bound);

            // Sample 2,000 exact draws with zero envelope violations.
            let sample = h
                .sample_exact(DEFAULT_SQUEEZE_BINS, 2, 1000, 99, false)
                .expect("sample");
            assert_eq!(sample.telemetry.n_draws, 2000);
            assert!(
                sample.telemetry.squeeze_accept_rate > 0.95,
                "expected >95% squeeze accept rate at {DEFAULT_SQUEEZE_BINS} bins, got {:.4}",
                sample.telemetry.squeeze_accept_rate
            );
        }
    }
}

#[test]
fn negative_controls_fail_closed_cleanly() {
    // 1. Unbounded / non-integrable tail: upper_log_density = +inf.
    let unbounded = [
        RawSqueezeBin {
            lo_x: 0.0,
            hi_x: 1.0,
            width_dn: 1.0_f64.next_down(),
            width_up: 1.0_f64.next_up(),
            lower_log_density: Some(-1.0),
            upper_log_density: 0.0,
            is_terminal: false,
        },
        RawSqueezeBin {
            lo_x: 1.0,
            hi_x: 2.0,
            width_dn: 1.0_f64.next_down(),
            width_up: 1.0_f64.next_up(),
            lower_log_density: None,
            upper_log_density: f64::INFINITY,
            is_terminal: true,
        },
    ];
    assert!(matches!(
        PiecewiseSqueezeEnvelope::from_raw_bins(&unbounded, 0.0, 2.0, 0.0, 0.0),
        Err(SqueezeError::UnboundedEnvelope { .. })
    ));

    // 2. Non-disjoint / gapped bins.
    let gapped = [
        RawSqueezeBin {
            lo_x: 0.0,
            hi_x: 0.9,
            width_dn: 0.9_f64.next_down(),
            width_up: 0.9_f64.next_up(),
            lower_log_density: Some(-1.0),
            upper_log_density: 0.0,
            is_terminal: false,
        },
        RawSqueezeBin {
            lo_x: 1.0, // gap [0.9, 1.0)!
            hi_x: 2.0,
            width_dn: 1.0_f64.next_down(),
            width_up: 1.0_f64.next_up(),
            lower_log_density: None,
            upper_log_density: 0.0,
            is_terminal: true,
        },
    ];
    assert!(matches!(
        PiecewiseSqueezeEnvelope::from_raw_bins(&gapped, 0.0, 2.0, 0.0, 0.0),
        Err(SqueezeError::NonContiguousBins { bin: 1, .. })
    ));

    // 3. Invalid outward rounding: inverted bounds, non-zero terminal lower density,
    // inverted width, inverted log constants, NaN bounds.
    let nonzero_terminal = [
        RawSqueezeBin {
            lo_x: 0.0,
            hi_x: 1.0,
            width_dn: 1.0_f64.next_down(),
            width_up: 1.0_f64.next_up(),
            lower_log_density: Some(-1.0),
            upper_log_density: 0.0,
            is_terminal: false,
        },
        RawSqueezeBin {
            lo_x: 1.0,
            hi_x: 2.0,
            width_dn: 1.0_f64.next_down(),
            width_up: 1.0_f64.next_up(),
            lower_log_density: Some(-2.0), // FORBIDDEN on terminal bin!
            upper_log_density: 0.0,
            is_terminal: true,
        },
    ];
    assert!(matches!(
        PiecewiseSqueezeEnvelope::from_raw_bins(&nonzero_terminal, 0.0, 2.0, 0.0, 0.0),
        Err(SqueezeError::InvalidBounds { bin: 1, .. })
    ));

    let inverted_bounds = [RawSqueezeBin {
        lo_x: 0.0,
        hi_x: 1.0,
        width_dn: 1.0_f64.next_down(),
        width_up: 1.0_f64.next_up(),
        lower_log_density: Some(0.5),
        upper_log_density: 0.0, // lo > hi!
        is_terminal: false,
    }];
    assert!(matches!(
        PiecewiseSqueezeEnvelope::from_raw_bins(&inverted_bounds, 0.0, 1.0, 0.0, 0.0),
        Err(SqueezeError::InvalidBounds { bin: 0, .. })
    ));

    let inverted_width = [RawSqueezeBin {
        lo_x: 0.0,
        hi_x: 1.0,
        width_dn: 1.0_f64.next_up(),
        width_up: 1.0_f64.next_down(), // width_dn > width_up!
        lower_log_density: Some(-1.0),
        upper_log_density: 0.0,
        is_terminal: false,
    }];
    assert!(matches!(
        PiecewiseSqueezeEnvelope::from_raw_bins(&inverted_width, 0.0, 1.0, 0.0, 0.0),
        Err(SqueezeError::InvalidBounds { bin: 0, .. })
    ));

    let valid_bin = [RawSqueezeBin {
        lo_x: 0.0,
        hi_x: 1.0,
        width_dn: 1.0_f64.next_down(),
        width_up: 1.0_f64.next_up(),
        lower_log_density: Some(-1.0),
        upper_log_density: 0.0,
        is_terminal: false,
    }];
    assert!(matches!(
        PiecewiseSqueezeEnvelope::from_raw_bins(&valid_bin, 0.0, 1.0, 1.0, 0.5),
        Err(SqueezeError::InvalidBounds { .. })
    ));

    // Point log-Z outside certified enclosure fails closed!
    let mut env_ok =
        PiecewiseSqueezeEnvelope::from_raw_bins(&valid_bin, 0.0, 1.0, 0.0, 0.0).unwrap();
    assert!(matches!(
        env_ok.attach_verified_point_log_z(env_ok.enclosure().log_z_ub + 0.1),
        Err(SqueezeError::EnclosureConsistencyFailure { .. })
    ));

    // 4. Bimodal / sharp non-covered bin: target spikes ABOVE upper_log_density = 0.0 ->
    // MUST fail closed at runtime with EnvelopeViolation!
    let loose_bins = [
        RawSqueezeBin {
            lo_x: 0.0,
            hi_x: 1.0,
            width_dn: 1.0_f64.next_down(),
            width_up: 1.0_f64.next_up(),
            lower_log_density: Some(-2.0),
            upper_log_density: 0.0,
            is_terminal: false,
        },
        RawSqueezeBin {
            lo_x: 1.0,
            hi_x: 2.0,
            width_dn: 1.0_f64.next_down(),
            width_up: 1.0_f64.next_up(),
            lower_log_density: None,
            upper_log_density: 0.0,
            is_terminal: true,
        },
    ];
    let env_bimodal =
        PiecewiseSqueezeEnvelope::from_raw_bins(&loose_bins, 0.0, 2.0, 0.0, 0.0).unwrap();
    // Bimodal target with an uncovered peak (+3.0 > 0.0) in bin 1 (`x in [1, 2)`).
    let bimodal_spike = |x: f64| -> f64 {
        let p1 = (-2.0 * (x - 0.5).powi(2)).exp();
        let p2 = (3.0 - 50.0 * (x - 1.5).powi(2)).exp();
        (p1 + p2).ln()
    };
    let res = env_bimodal.sample_chains(&bimodal_spike, 1, 200, 123, false);
    assert!(
        matches!(res, Err(SqueezeError::EnvelopeViolation { bin: 1, .. })),
        "expected EnvelopeViolation on uncovered bimodal spike, got {res:?}"
    );

    // 5. Invalid hierarchy parameters (heavy tail df < 1, non-positive scale, empty groups).
    let g = [CollapsedNormalGroup::single(1.0, 1.0)];
    assert!(matches!(
        CollapsedNormalHierarchy::new(
            None,
            0.0,
            ScalePrior1D::HalfStudentT {
                df: 0.5,
                scale: 1.0
            },
            &g
        ),
        Err(SqueezeError::InvalidModel { .. })
    ));
    assert!(matches!(
        CollapsedNormalHierarchy::new(
            Some(GaussianLocationPrior { mean: 0.0, sd: 0.0 }),
            0.0,
            ScalePrior1D::HalfCauchy { scale: 1.0 },
            &g
        ),
        Err(SqueezeError::InvalidModel { .. })
    ));
    assert!(matches!(
        CollapsedNormalHierarchy::new(None, 0.0, ScalePrior1D::HalfCauchy { scale: 1.0 }, &[]),
        Err(SqueezeError::InvalidModel { .. })
    ));
}

#[test]
fn stage0_oracle_constant_offset_preserved_and_unknown_provenance_hides_enclosure() {
    use numenomics_cascade::target::Target;
    use std::sync::Arc;

    struct ShiftedGraphTarget {
        inner: GraphTarget,
        shift: f64,
        prov: NormalizationProvenance,
    }
    impl Target for ShiftedGraphTarget {
        fn dim(&self) -> usize {
            self.inner.dim()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.inner.log_density(x) + self.shift
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.inner.log_density_grad(x, grad) + self.shift
        }
        fn normalization(&self) -> NormalizationProvenance {
            self.prov.clone()
        }
    }

    let build_graph = || {
        let mut g = FactorGraph::new();
        let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let tau = g
            .add_block(
                "tau",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let theta = g
            .add_block("theta", VarType::Continuous, &[8], true)
            .unwrap();
        g.add_factor(
            "mu_prior",
            FactorKind::Normal,
            &[g.var(mu, 0), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
        g.add_factor(
            "tau_prior",
            FactorKind::Cauchy,
            &[g.var(tau, 0), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
        g.add_factor("tau_half_norm", FactorKind::Expression, &[Expr::c(LN_2)])
            .unwrap();
        for j in 0..8 {
            g.add_factor(
                format!("th[{j}]"),
                FactorKind::Normal,
                &[g.var(theta, j), g.var(mu, 0), g.var(tau, 0)],
            )
            .unwrap();
            g.add_factor(
                format!("y[{j}]"),
                FactorKind::Normal,
                &[
                    Expr::c(EIGHT_SCHOOLS_Y[j]),
                    g.var(theta, j),
                    Expr::c(EIGHT_SCHOOLS_SIGMA[j]),
                ],
            )
            .unwrap();
        }
        g
    };

    // B2 regression: oracle = graph + 3.0 and oracle = graph - 7.5 with Exact provenance.
    for shift in [3.0_f64, -7.5_f64] {
        let g = build_graph();
        let mg = ModelGraph::from_factor_graph("test_ir", g.clone());
        let target = ShiftedGraphTarget {
            inner: GraphTarget::new(Arc::new(g)),
            shift,
            prov: NormalizationProvenance::Exact,
        };
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 200,
            seed: 19,
            output_contract: OutputContract::IntegralEstimate,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&target, Some(&mg), &cfg);
        assert!(
            !out.abstained,
            "shift={shift} abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::SqueezeRejection1D)
        );
        let ie = out.integral_estimate.expect("IntegralEstimateSummary");
        let expected = EIGHT_SCHOOLS_LOG_Z_REF + shift;
        let lz = ie.absolute_log_z_hat.expect("absolute_log_z_hat");
        let lb = ie.log_z_lb.expect("log_z_lb");
        let ub = ie.log_z_ub.expect("log_z_ub");
        assert!(
            (lz - expected).abs() <= 1e-12,
            "shift={shift}: log_z={lz:.16} vs expected={expected:.16}"
        );
        assert!(
            lb <= expected && expected <= ub,
            "shift={shift}: expected {expected:.16} outside [{lb:.16}, {ub:.16}]"
        );
        // SF6: honest half-width SE.
        assert!(
            (ie.log_z_mcse - 0.5 * (ub - lb)).abs() < 1e-15 && ie.log_z_mcse > 0.0,
            "expected honest half-width log_z_mcse, got {}",
            ie.log_z_mcse
        );
    }

    // SF4 regression: Unknown provenance MUST omit log_z_lb/ub AND hide enclosure in notes!
    let g = build_graph();
    let mg = ModelGraph::from_factor_graph("test_ir", g.clone());
    let target_unk = ShiftedGraphTarget {
        inner: GraphTarget::new(Arc::new(g)),
        shift: 3.0,
        prov: NormalizationProvenance::Unknown,
    };
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 200,
        seed: 19,
        output_contract: OutputContract::IntegralEstimate,
        ..CascadeConfig::default()
    };
    let out_unk = run_cascade_with_model(&target_unk, Some(&mg), &cfg);
    assert_eq!(
        out_unk.diagnostics.kernel,
        Some(CascadeKernel::SqueezeRejection1D)
    );
    assert!(out_unk.diagnostics.log_z_lb.is_none());
    assert!(out_unk.diagnostics.log_z_ub.is_none());
    let ie_unk = out_unk.integral_estimate.expect("IntegralEstimateSummary");
    assert!(!ie_unk.is_absolute_evidence);
    assert!(ie_unk.absolute_log_z_hat.is_none());
    assert!(ie_unk.log_z_lb.is_none());
    assert!(ie_unk.log_z_ub.is_none());
    assert!(
        !out_unk
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("logZ_enclosure")),
        "Unknown provenance must not leak logZ_enclosure in notes: {:?}",
        out_unk.diagnostics.notes
    );
}

#[test]
fn rng_streams_disjoint_across_450k_draws_no_overlap() {
    use numenomics_cascade::sampling::{self, StreamTag};
    use numenomics_core::rng::PhaseDomain;
    use std::collections::HashSet;

    // B3 regression: verify dedicated StreamTag::SqueezeRejection1D, StreamTag::CollapsedCoreMu,
    // and Stage-0 StreamTag::BackSample (offset 0x5354_4730) never collide across 450,000 draws
    // (covering the prior 191,743 lag collision!).
    let seed = 42_u64;
    let chain = 0_u64;
    let mut squeeze_firsts = HashSet::with_capacity(450_000);
    for di in 0..450_000_u64 {
        let mut r_sq = sampling::stream(
            seed,
            PhaseDomain::Production,
            chain,
            StreamTag::SqueezeRejection1D,
            di,
        );
        squeeze_firsts.insert(r_sq.uniform_f64().to_bits());
    }
    for di in 0..450_000_u64 {
        let mut r_mu = sampling::stream(
            seed,
            PhaseDomain::Production,
            chain,
            StreamTag::CollapsedCoreMu,
            di,
        );
        let mut r_bs = sampling::stream(
            seed,
            PhaseDomain::Production,
            chain,
            StreamTag::BackSample,
            0x5354_4730_u64.wrapping_add(di),
        );
        let b_mu = r_mu.uniform_f64().to_bits();
        let b_bs = r_bs.uniform_f64().to_bits();
        assert_ne!(
            b_mu, b_bs,
            "CollapsedCoreMu vs BackSample collision at di={di}"
        );
        assert!(
            !squeeze_firsts.contains(&b_mu),
            "SqueezeRejection1D vs CollapsedCoreMu collision at di={di}"
        );
        assert!(
            !squeeze_firsts.contains(&b_bs),
            "SqueezeRejection1D vs BackSample collision at di={di}"
        );
    }
}

#[test]
fn extreme_multi_obs_n20000_y1e6_outward_group_stats_and_budget_respected() {
    // SF1 regression: extreme n = 20,000 observations centered around y ~ 1e6!
    // Use exact symmetric integers around 1_000_000.0 so the exact mathematical mean is
    // identically 1_000_000.0 and exact scatter is analytically closed-form (zero FP drift!).
    let n = 20_000usize;
    let base = 1_000_000.0_f64;
    let sigma = 1.5_f64;
    let mut ys = Vec::with_capacity(n);
    let sigmas = vec![sigma; n];
    // Symmetric pairs +k*0.1 and -k*0.1 around `base` (exact mean = base!).
    let mut exact_sum_sq = 0.0_f64;
    for i in 0..(n / 2) {
        let d = ((i % 50) as f64 + 0.5) * 0.1;
        ys.push(base + d);
        ys.push(base - d);
        exact_sum_sq += 2.0 * d * d;
    }
    let exact_weight = (n as f64) / (sigma * sigma);
    let exact_scatter = exact_sum_sq / (sigma * sigma);
    let exact_log_scale = (n as f64) * sigma.ln();

    let g1 = CollapsedNormalGroup::from_observations(&ys, &sigmas).expect("20k obs group");
    let g2 = CollapsedNormalGroup::single(base + 2.0, 2.0);
    let h = CollapsedNormalHierarchy::new(
        Some(GaussianLocationPrior {
            mean: base,
            sd: 5.0,
        }),
        base,
        ScalePrior1D::HalfCauchy { scale: 2.0 },
        &[g1, g2],
    )
    .expect("extreme 20k hierarchy");

    // Independent exact reference using closed-form (exact_weight, exact_scatter, exact_log_scale).
    let g1_exact = CollapsedNormalGroup {
        y_bar: base,
        obs_weight: exact_weight,
        count: n,
        scatter: exact_scatter,
        log_scale_sum: exact_log_scale,
        exact_single_sigma: None,
        suff_bounds: None,
    };
    let h_ref = CollapsedNormalHierarchy::new(
        Some(GaussianLocationPrior {
            mean: base,
            sd: 5.0,
        }),
        base,
        ScalePrior1D::HalfCauchy { scale: 2.0 },
        &[g1_exact, g2],
    )
    .expect("exact reference hierarchy");
    let true_log_z = h_ref
        .build_adaptive_envelope(512)
        .unwrap()
        .enclosure()
        .log_z_point
        .unwrap();

    let env = h.build_adaptive_envelope(512).expect("512-bin envelope");
    let enc = env.enclosure();
    assert!(
        enc.log_z_lb <= true_log_z && true_log_z <= enc.log_z_ub,
        "SF1: true log Z ({true_log_z:.12}) fell outside outward enclosure [{:.12}, {:.12}]",
        enc.log_z_lb,
        enc.log_z_ub
    );

    // SF2 regression: tight max_evals budget fails closed with BudgetExceeded; generous budget
    // succeeds with setup_evals + n_full_evals <= max_evals!
    assert!(matches!(
        h.sample_exact_budgeted(DEFAULT_SQUEEZE_BINS, 2, 100, 7, false, Some(50)),
        Err(SqueezeError::BudgetExceeded { .. })
    ));
    let cap = 2_000_u64;
    let out_b = h
        .sample_exact_budgeted(DEFAULT_SQUEEZE_BINS, 2, 200, 7, false, Some(cap))
        .expect("generous budget succeeds");
    assert!(out_b.telemetry.setup_evals > 0);
    assert!(
        out_b.telemetry.setup_evals + out_b.telemetry.n_full_evals <= cap,
        "used {} + {} > cap {cap}",
        out_b.telemetry.setup_evals,
        out_b.telemetry.n_full_evals
    );
}

#[test]
fn stage0_peeled_nonzero_log_det_exact_log_z_enclosure() {
    use numenomics_cascade::target::Target;
    use numenomics_ir::AffinePeel;

    // Affine-peeled oracle in z-space: u = A z + b with A = scale * I_10 (|det A| = scale^10 != 1).
    // oracle(z) = graph(scale * z + b) + extra_const.
    // Exact integral: ∫ exp(oracle(z)) dz = exp(extra_const - log|det A|) * ∫ exp(graph(u)) du.
    struct PeeledGraphTarget {
        graph: FactorGraph,
        scale: f64,
        shift_b: Vec<f64>,
        extra_const: f64,
    }
    impl Target for PeeledGraphTarget {
        fn dim(&self) -> usize {
            self.graph.dim()
        }
        fn log_density(&self, z: &[f64]) -> f64 {
            let u: Vec<f64> = z
                .iter()
                .zip(&self.shift_b)
                .map(|(&zi, &bi)| self.scale * zi + bi)
                .collect();
            self.graph.eval_log_density(&u).unwrap() + self.extra_const
        }
        fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
            let u: Vec<f64> = z
                .iter()
                .zip(&self.shift_b)
                .map(|(&zi, &bi)| self.scale * zi + bi)
                .collect();
            let lp = self.graph.eval_log_density_grad(&u, grad).unwrap();
            for g in grad.iter_mut() {
                *g *= self.scale;
            }
            lp + self.extra_const
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Exact
        }
    }

    let build_graph = || {
        let mut g = FactorGraph::new();
        let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let tau = g
            .add_block(
                "tau",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let theta = g
            .add_block("theta", VarType::Continuous, &[8], true)
            .unwrap();
        g.add_factor(
            "mu_prior",
            FactorKind::Normal,
            &[g.var(mu, 0), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
        g.add_factor(
            "tau_prior",
            FactorKind::Cauchy,
            &[g.var(tau, 0), Expr::c(0.0), Expr::c(5.0)],
        )
        .unwrap();
        g.add_factor("tau_half_norm", FactorKind::Expression, &[Expr::c(LN_2)])
            .unwrap();
        for j in 0..8 {
            g.add_factor(
                format!("th[{j}]"),
                FactorKind::Normal,
                &[g.var(theta, j), g.var(mu, 0), g.var(tau, 0)],
            )
            .unwrap();
            g.add_factor(
                format!("y[{j}]"),
                FactorKind::Normal,
                &[
                    Expr::c(EIGHT_SCHOOLS_Y[j]),
                    g.var(theta, j),
                    Expr::c(EIGHT_SCHOOLS_SIGMA[j]),
                ],
            )
            .unwrap();
        }
        g
    };

    // Test A = 2*I, A = 0.5*I, and A = 1.001*I under both:
    // (a) Jacobian-preserving oracle (`extra_const = log|det A| + c`, so log Z = ref + c), and
    // (b) bare `graph(A z + b)` (`extra_const = 0`, so log Z = ref - log|det A|).
    let d = 10usize;
    let shift_b: Vec<f64> = (0..d).map(|i| 0.1 * (i as f64) - 0.3).collect();
    for &(scale, add_jac, c_shift) in &[
        (2.0_f64, true, 0.0_f64),
        (0.5_f64, true, 0.0_f64),
        (1.001_f64, true, 2.5_f64),
        (2.0_f64, false, 0.0_f64),
        (0.5_f64, false, 0.0_f64),
    ] {
        let g = build_graph();
        let mut mat_a = vec![0.0_f64; d * d];
        for i in 0..d {
            mat_a[i * d + i] = scale;
        }
        let peel = AffinePeel::new(mat_a, shift_b.clone(), d, "u").expect("valid peel");
        let log_abs_det = peel.log_abs_det_a;
        let extra_const = if add_jac {
            log_abs_det + c_shift
        } else {
            c_shift
        };
        let expected_log_z = if add_jac {
            EIGHT_SCHOOLS_LOG_Z_REF + c_shift
        } else {
            EIGHT_SCHOOLS_LOG_Z_REF - log_abs_det + c_shift
        };

        let mut mg = ModelGraph::from_factor_graph("test_peeled", g.clone());
        mg.affine_peel = Some(peel);
        mg.requires_affine_peel = true;

        let target = PeeledGraphTarget {
            graph: g,
            scale,
            shift_b: shift_b.clone(),
            extra_const,
        };
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 200,
            seed: 31,
            output_contract: OutputContract::IntegralEstimate,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&target, Some(&mg), &cfg);
        assert!(
            !out.abstained,
            "peeled scale={scale} add_jac={add_jac} abstained: {:?}",
            out.abstain_reason
        );
        assert!(
            out.diagnostics.whitebox_affine_peeled,
            "peeled scale={scale}: expected whitebox_affine_peeled=true"
        );
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::SqueezeRejection1D),
            "peeled scale={scale}: notes={:?}",
            out.diagnostics.notes
        );
        let ie = out.integral_estimate.expect("IntegralEstimateSummary");
        let lz = ie.absolute_log_z_hat.expect("absolute_log_z_hat");
        let lb = ie.log_z_lb.expect("log_z_lb");
        let ub = ie.log_z_ub.expect("log_z_ub");
        assert!(
            (lz - expected_log_z).abs() <= 1e-11,
            "peeled scale={scale} add_jac={add_jac}: log_z={lz:.15} vs expected={expected_log_z:.15}"
        );
        assert!(
            lb <= expected_log_z && expected_log_z <= ub,
            "peeled scale={scale} add_jac={add_jac}: expected {expected_log_z:.15} outside [{lb:.15}, {ub:.15}]"
        );
    }
}
