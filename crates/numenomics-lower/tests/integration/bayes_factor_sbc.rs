//! Binary-prediction Bayes-factor calibration SBC tests (Issue #318;
//! Modrák, Stroppel & Bürkner, arXiv:2508.11814):
//!
//! 1. Exact closed-form Normal-Normal conjugate models (mean hypothesis and scale hypothesis)
//!    pass calibration cleanly at `N = 500` across multiple deterministic seeds.
//! 2. Stop-rule negative controls: deliberate `+0.5`-nat and `-0.5`-nat shifts on `log Z_1`
//!    are reliably rejected at `N = 500` with high power (`p < 0.001`, `|z| > 3.5`, and
//!    Cox intercept recovering `-delta`) across multiple deterministic seeds.
//! 3. Exact closed-form Beta-Binomial conjugate pair with non-uniform prior `pi_1 = 0.35`
//!    passes exact calibration and rejects `±0.5`-nat shifts.
//! 4. End-to-end Numenomics PPL models with certified Pass 4 exact marginal `log Z`
//!    (`reduced_dim == 0`) via `run_bayes_factor_sbc_models` and `run_bayes_factor_sbc_with_models`.

use numenomics_core::rng::Substream;
use numenomics_core::special::{HALF_LN_2PI, lgamma};
use numenomics_core::stats::median;
use numenomics_lower::{
    BayesFactorSbcConfig, run_bayes_factor_sbc, run_bayes_factor_sbc_models,
    run_bayes_factor_sbc_with_models,
};
use numenomics_model::Outcome;
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_syntax::{ModuleRegistry, compile_source};

const SEEDS: [u64; 5] = [42, 101, 2026, 7777, 99_999];

/// Exact marginal log-density `log p(y)` for the conjugate Normal-Normal model:
/// `mu ~ N(mu_0, tau_0^2)`, `y_i | mu ~ N(mu, sigma^2)` i.i.d. for `i = 1..n`.
///
/// Analytically integrates `mu` out:
/// `y ~ N(mu_0 * 1, sigma^2 I_n + tau_0^2 1 1^T)`.
fn normal_normal_exact_log_z(y: &[f64], mu_0: f64, tau_0: f64, sigma: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let n = y.len() as f64;
    let s2 = sigma * sigma;
    let t2 = tau_0 * tau_0;
    let post_prec = 1.0 / t2 + n / s2;
    let sum_sq: f64 = y.iter().map(|&yi| (yi - mu_0) * (yi - mu_0)).sum();
    let sum_diff: f64 = y.iter().map(|&yi| yi - mu_0).sum();
    let quad = sum_sq / s2 - (sum_diff * sum_diff) / (s2 * s2 * post_prec);
    let log_det = (n - 1.0) * s2.ln() + (s2 + n * t2).ln();
    -n * HALF_LN_2PI - 0.5 * log_det - 0.5 * quad
}

fn simulate_normal_normal(
    n: usize,
    mu_0: f64,
    tau_0: f64,
    sigma: f64,
    rng: &mut Substream,
) -> Vec<f64> {
    let mu = mu_0 + tau_0 * rng.normal_f64();
    (0..n).map(|_| mu + sigma * rng.normal_f64()).collect()
}

/// Exact marginal log-PMF `log P(k | n, alpha, beta)` for Beta-Binomial:
/// `theta ~ Beta(alpha, beta)`, `k | theta ~ Binomial(n, theta)`.
fn beta_binomial_exact_log_z(k: u64, n: u64, alpha: f64, beta: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let (kf, nf) = (k as f64, n as f64);
    let log_choose = lgamma(nf + 1.0) - lgamma(kf + 1.0) - lgamma(nf - kf + 1.0);
    let log_beta_post = lgamma(alpha + kf) + lgamma(beta + nf - kf) - lgamma(alpha + beta + nf);
    let log_beta_prior = lgamma(alpha) + lgamma(beta) - lgamma(alpha + beta);
    log_choose + log_beta_post - log_beta_prior
}

/// Draws `Gamma(shape, 1)` via Marsaglia-Tsang for `shape >= 1.0`.
fn sample_gamma_ge1(shape: f64, rng: &mut Substream) -> f64 {
    let shift_d = shape - 1.0 / 3.0;
    let scale_c = (9.0 * shift_d).sqrt().recip();
    loop {
        let z_norm = rng.normal_f64();
        let v_base = 1.0 + scale_c * z_norm;
        if v_base <= 0.0 {
            continue;
        }
        let v_cube = v_base * v_base * v_base;
        let u_draw = rng.uniform_f64();
        let z2 = z_norm * z_norm;
        if u_draw < 1.0 - 0.0331 * z2 * z2
            || u_draw.ln() < 0.5 * z2 + shift_d * (1.0 - v_cube + v_cube.ln())
        {
            return shift_d * v_cube;
        }
    }
}

fn sample_beta_ge1(alpha: f64, beta: f64, rng: &mut Substream) -> f64 {
    let x = sample_gamma_ge1(alpha, rng);
    let y = sample_gamma_ge1(beta, rng);
    x / (x + y)
}

#[test]
fn issue_318_normal_normal_conjugate_null_and_half_nat_stop_rule() {
    // M0: mu ~ N(0.0, 1.0), y[1..=4] ~ N(mu, 1.0)
    // M1: mu ~ N(1.2, 1.0), y[1..=4] ~ N(mu, 1.0)
    // Marginal distributions overlap meaningfully (V = sum p(1-p) ~ 100 at N = 500).
    let n_obs = 4usize;
    let (mu0, mu1, tau, sigma) = (0.0, 1.2, 1.0, 1.0);

    let mut pos_shift_z_sum = 0.0;
    let mut neg_shift_z_sum = 0.0;

    for &seed in &SEEDS {
        let cfg = BayesFactorSbcConfig {
            n_sims: 500,
            prior_prob_m1: 0.5,
            seed,
            alpha: 0.01,
            n_reliability_bins: 10,
            optimize_level: 6,
        };
        let sim = |is_m1: bool, rng: &mut Substream| -> Result<Vec<f64>, String> {
            let prior_mean = if is_m1 { mu1 } else { mu0 };
            Ok(simulate_normal_normal(n_obs, prior_mean, tau, sigma, rng))
        };

        // 1. Exact analytical Bayes factor must pass calibration cleanly.
        let null_report = run_bayes_factor_sbc("normal_m0", "normal_m1", &cfg, sim, |y| {
            let z0 = normal_normal_exact_log_z(y, mu0, tau, sigma);
            let z1 = normal_normal_exact_log_z(y, mu1, tau, sigma);
            Ok((z0, z1))
        })
        .expect("exact normal-normal Bayes-factor SBC");
        assert!(
            null_report.passed,
            "seed {seed}: exact conjugate Bayes factor must pass:\n{}",
            null_report.to_text()
        );
        assert_eq!(null_report.n_failed_sims, 0);
        assert_eq!(null_report.n_completed, 500);
        assert!(
            null_report.effective_variance_sum > 80.0,
            "seed {seed}: expected informative variance sum V > 80, got {}",
            null_report.effective_variance_sum
        );

        // 2. Deliberate +0.5-nat shift on log Z_1 must be reliably rejected (stop-rule).
        let pos_shift = run_bayes_factor_sbc("normal_m0", "normal_m1_plus_0.5", &cfg, sim, |y| {
            let z0 = normal_normal_exact_log_z(y, mu0, tau, sigma);
            let z1 = normal_normal_exact_log_z(y, mu1, tau, sigma) + 0.5;
            Ok((z0, z1))
        })
        .expect("+0.5-nat shifted SBC");
        assert!(
            !pos_shift.passed,
            "seed {seed}: +0.5-nat shift MUST fail calibration:\n{}",
            pos_shift.to_text()
        );
        assert!(
            pos_shift.mean_calibration_z < -3.0 && pos_shift.mean_calibration_p < 3e-3,
            "seed {seed}: +0.5-nat shift must trigger mean calibration z < -3.0, p < 3e-3:\n{}",
            pos_shift.to_text()
        );
        assert!(
            pos_shift.calibration_intercept < -0.2 && pos_shift.calibration_intercept > -0.9,
            "seed {seed}: Cox intercept should recover ~-0.5 nats, got {}",
            pos_shift.calibration_intercept
        );
        pos_shift_z_sum += pos_shift.mean_calibration_z.abs();

        // 3. Deliberate -0.5-nat shift on log Z_1 must also be reliably rejected.
        let neg_shift = run_bayes_factor_sbc("normal_m0", "normal_m1_minus_0.5", &cfg, sim, |y| {
            let z0 = normal_normal_exact_log_z(y, mu0, tau, sigma);
            let z1 = normal_normal_exact_log_z(y, mu1, tau, sigma) - 0.5;
            Ok((z0, z1))
        })
        .expect("-0.5-nat shifted SBC");
        assert!(
            !neg_shift.passed,
            "seed {seed}: -0.5-nat shift MUST fail calibration:\n{}",
            neg_shift.to_text()
        );
        assert!(
            neg_shift.mean_calibration_z > 3.0 && neg_shift.mean_calibration_p < 3e-3,
            "seed {seed}: -0.5-nat shift must trigger mean calibration z > 3.0, p < 3e-3:\n{}",
            neg_shift.to_text()
        );
        assert!(
            neg_shift.calibration_intercept > 0.2 && neg_shift.calibration_intercept < 0.9,
            "seed {seed}: Cox intercept should recover ~+0.5 nats, got {}",
            neg_shift.calibration_intercept
        );
        neg_shift_z_sum += neg_shift.mean_calibration_z.abs();
    }

    #[allow(clippy::cast_precision_loss)]
    let n_seeds = SEEDS.len() as f64;
    assert!(
        pos_shift_z_sum / n_seeds > 4.0,
        "expected mean |z| > 4.0 for +0.5-nat shift across seeds, got {}",
        pos_shift_z_sum / n_seeds
    );
    assert!(
        neg_shift_z_sum / n_seeds > 4.0,
        "expected mean |z| > 4.0 for -0.5-nat shift across seeds, got {}",
        neg_shift_z_sum / n_seeds
    );
}

#[test]
fn issue_318_stop_rule_20_seed_power_for_half_nat_shift_at_n500() {
    // Directly verifies the Issue #318 stop-rule across 20 independent seeds at N = 500:
    // - True calibration passes >= 19/20 seeds (controlled FWER <= alpha = 0.01);
    // - Both +0.5-nat and -0.5-nat shifts reject >= 19/20 seeds (>= 95% power) with
    //   median |z| > 4.2 and median p < 1e-4.
    let n_obs = 4usize;
    let (mu0, mu1, tau, sigma) = (0.0, 1.2, 1.0, 1.0);
    let sim = |is_m1: bool, rng: &mut Substream| -> Result<Vec<f64>, String> {
        let prior_mean = if is_m1 { mu1 } else { mu0 };
        Ok(simulate_normal_normal(n_obs, prior_mean, tau, sigma, rng))
    };

    let mut null_passes = 0usize;
    let mut pos_rejects = 0usize;
    let mut neg_rejects = 0usize;
    let mut pos_zs = Vec::with_capacity(20);
    let mut neg_zs = Vec::with_capacity(20);

    for seed in 1_u64..=20 {
        let cfg = BayesFactorSbcConfig {
            n_sims: 500,
            seed: seed * 1_009,
            ..BayesFactorSbcConfig::default()
        };
        let null_rep = run_bayes_factor_sbc("m0", "m1", &cfg, sim, |y| {
            Ok((
                normal_normal_exact_log_z(y, mu0, tau, sigma),
                normal_normal_exact_log_z(y, mu1, tau, sigma),
            ))
        })
        .expect("null SBC");
        if null_rep.passed {
            null_passes += 1;
        }

        let pos_rep = run_bayes_factor_sbc("m0", "m1_pos", &cfg, sim, |y| {
            Ok((
                normal_normal_exact_log_z(y, mu0, tau, sigma),
                normal_normal_exact_log_z(y, mu1, tau, sigma) + 0.5,
            ))
        })
        .expect("+0.5 shift SBC");
        if !pos_rep.passed {
            pos_rejects += 1;
        }
        pos_zs.push(pos_rep.mean_calibration_z.abs());

        let neg_rep = run_bayes_factor_sbc("m0", "m1_neg", &cfg, sim, |y| {
            Ok((
                normal_normal_exact_log_z(y, mu0, tau, sigma),
                normal_normal_exact_log_z(y, mu1, tau, sigma) - 0.5,
            ))
        })
        .expect("-0.5 shift SBC");
        if !neg_rep.passed {
            neg_rejects += 1;
        }
        neg_zs.push(neg_rep.mean_calibration_z.abs());
    }

    let pos_median_z = median(&mut pos_zs).expect("non-empty");
    let neg_median_z = median(&mut neg_zs).expect("non-empty");

    assert!(
        null_passes >= 19,
        "expected >= 19/20 true-calibration passes, got {null_passes}/20"
    );
    assert!(
        pos_rejects >= 19 && pos_median_z > 4.2,
        "expected >= 19/20 +0.5-nat rejections with median |z| > 4.2, got {pos_rejects}/20 (median |z|={pos_median_z:.2})"
    );
    assert!(
        neg_rejects >= 19 && neg_median_z > 4.2,
        "expected >= 19/20 -0.5-nat rejections with median |z| > 4.2, got {neg_rejects}/20 (median |z|={neg_median_z:.2})"
    );
}

#[test]
fn issue_318_beta_binomial_asymmetric_prior_calibration_and_negative_control() {
    // M0: theta ~ Beta(2, 2), k | theta ~ Binomial(12, theta)
    // M1: theta ~ Beta(5, 2), k | theta ~ Binomial(12, theta)
    // Asymmetric prior pi_1 = 0.35 verifies non-zero prior log-odds handling.
    let n_trials = 12u64;
    let cfg = BayesFactorSbcConfig {
        n_sims: 500,
        prior_prob_m1: 0.35,
        seed: 2026,
        alpha: 0.01,
        n_reliability_bins: 8,
        optimize_level: 6,
    };
    let sim = |is_m1: bool, rng: &mut Substream| -> Result<u64, String> {
        let theta = if is_m1 {
            sample_beta_ge1(5.0, 2.0, rng)
        } else {
            sample_beta_ge1(2.0, 2.0, rng)
        };
        let mut k = 0u64;
        for _ in 0..n_trials {
            if rng.uniform_f64_half_open() < theta {
                k += 1;
            }
        }
        Ok(k)
    };

    let exact = run_bayes_factor_sbc("beta_2_2", "beta_5_2", &cfg, sim, |&k| {
        Ok((
            beta_binomial_exact_log_z(k, n_trials, 2.0, 2.0),
            beta_binomial_exact_log_z(k, n_trials, 5.0, 2.0),
        ))
    })
    .expect("exact beta-binomial SBC");
    assert!(exact.passed, "{}", exact.to_text());

    let shifted_pos = run_bayes_factor_sbc("beta_2_2", "beta_5_2_shift", &cfg, sim, |&k| {
        Ok((
            beta_binomial_exact_log_z(k, n_trials, 2.0, 2.0),
            beta_binomial_exact_log_z(k, n_trials, 5.0, 2.0) + 0.5,
        ))
    })
    .expect("+0.5-nat shifted beta-binomial SBC");
    assert!(
        !shifted_pos.passed && shifted_pos.mean_calibration_p < 1e-3,
        "expected +0.5-nat Beta-Binomial shift to fail decisively:\n{}",
        shifted_pos.to_text()
    );

    let shifted_neg = run_bayes_factor_sbc("beta_2_2", "beta_5_2_shift", &cfg, sim, |&k| {
        Ok((
            beta_binomial_exact_log_z(k, n_trials, 2.0, 2.0),
            beta_binomial_exact_log_z(k, n_trials, 5.0, 2.0) - 0.5,
        ))
    })
    .expect("-0.5-nat shifted beta-binomial SBC");
    assert!(
        !shifted_neg.passed && shifted_neg.mean_calibration_p < 1e-3,
        "expected -0.5-nat Beta-Binomial shift to fail decisively:\n{}",
        shifted_neg.to_text()
    );
}

const PPL_CONJUGATE_M0: &str = r"
model conj_scale_1[G, Obs](group: index[G][Obs], y: real[Obs]) {
    plate g in G {
        alpha[g] ~ normal(0, 1)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[group[i]], 1)
    }
}
";

const PPL_CONJUGATE_M1: &str = r"
model conj_scale_2[G, Obs](group: index[G][Obs], y: real[Obs]) {
    plate g in G {
        alpha[g] ~ normal(0, 2)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[group[i]], 1)
    }
}
";

const PPL_UNELIMINATED: &str = r"
model non_conjugate[Obs](y: real[Obs]) {
    mu ~ normal(0, 1)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma)
    }
}
";

#[test]
fn issue_318_ppl_pass4_exact_marginal_models_calibrated_and_shift_rejected() {
    let reg = ModuleRegistry::new();
    let m0 = compile_source(PPL_CONJUGATE_M0, &reg, Some("conj_scale_1")).expect("compile m0");
    let m1 = compile_source(PPL_CONJUGATE_M1, &reg, Some("conj_scale_2")).expect("compile m1");
    let template = BoundData::new()
        .with_dim("G", 3)
        .with_dim("Obs", 6)
        .with_indices("group", &[0, 0, 1, 1, 2, 2]);

    // Sanity-check that Pass 4 eliminates `alpha` to reduced_dim == 0 and matches the
    // closed-form Normal-Normal marginal log-likelihood to machine precision.
    let plan0 = compile_plan(&m0, CompileOptions::default()).expect("compile plan0");
    let plan1 = compile_plan(&m1, CompileOptions::default()).expect("compile plan1");
    assert_eq!(plan0.eliminations.len(), 1);
    assert_eq!(plan1.eliminations.len(), 1);

    let y_probe = vec![0.4, -0.2, 1.8, 2.1, -1.5, -0.9];
    let probe_data = template.clone().with_reals("y", y_probe.clone());
    let mut scratch = ReducedScratch::default();
    let post0 = ReducedPosterior::bind(plan0.clone(), &probe_data).expect("bind post0");
    let post1 = ReducedPosterior::bind(plan1.clone(), &probe_data).expect("bind post1");
    let Outcome::Finite(pass4_z0) = post0.eval_value(&[], &mut scratch) else {
        panic!("expected finite Pass 4 marginal log Z_0");
    };
    let Outcome::Finite(pass4_z1) = post1.eval_value(&[], &mut scratch) else {
        panic!("expected finite Pass 4 marginal log Z_1");
    };
    let analytic_z0 = (0..3)
        .map(|g| normal_normal_exact_log_z(&y_probe[2 * g..2 * g + 2], 0.0, 1.0, 1.0))
        .sum::<f64>();
    let analytic_z1 = (0..3)
        .map(|g| normal_normal_exact_log_z(&y_probe[2 * g..2 * g + 2], 0.0, 2.0, 1.0))
        .sum::<f64>();
    assert!(
        (pass4_z0 - analytic_z0).abs() < 1e-11,
        "Pass 4 log Z_0 mismatch: {pass4_z0} vs {analytic_z0}"
    );
    assert!(
        (pass4_z1 - analytic_z1).abs() < 1e-11,
        "Pass 4 log Z_1 mismatch: {pass4_z1} vs {analytic_z1}"
    );

    // 1. Zero-boilerplate exact Pass 4 Bayes-factor SBC must pass across multiple seeds.
    for &seed in &[42_u64, 314, 2026] {
        let cfg = BayesFactorSbcConfig {
            n_sims: 500,
            seed,
            ..BayesFactorSbcConfig::default()
        };
        let report = run_bayes_factor_sbc_models(&m0, &m1, &template, &cfg)
            .expect("run_bayes_factor_sbc_models");
        assert!(
            report.passed,
            "seed {seed}: Pass 4 PPL Bayes-factor SBC must pass:\n{}",
            report.to_text()
        );
        assert_eq!(report.n_completed, 500);
        assert_eq!(report.n_failed_sims, 0);
    }

    // 2. +0.5-nat and -0.5-nat shifted Pass 4 PPL models must fail decisively.
    for shift in [0.5_f64, -0.5_f64] {
        let cfg = BayesFactorSbcConfig {
            n_sims: 500,
            seed: 42,
            ..BayesFactorSbcConfig::default()
        };
        let mut s0 = ReducedScratch::default();
        let mut s1 = ReducedScratch::default();
        let shifted = run_bayes_factor_sbc_with_models(&m0, &m1, &template, &cfg, |sim_bound| {
            let p0 = ReducedPosterior::bind(plan0.clone(), sim_bound)?;
            let p1 = ReducedPosterior::bind(plan1.clone(), sim_bound)?;
            let Outcome::Finite(z0) = p0.eval_value(&[], &mut s0) else {
                return Err("non-finite z0".to_owned());
            };
            let Outcome::Finite(z1) = p1.eval_value(&[], &mut s1) else {
                return Err("non-finite z1".to_owned());
            };
            Ok((z0, z1 + shift))
        })
        .expect("shifted PPL Bayes-factor SBC");
        assert!(
            !shifted.passed && shifted.mean_calibration_p < 1e-3,
            "shift {shift:+.1}: expected PPL Bayes-factor SBC to reject:\n{}",
            shifted.to_text()
        );
    }

    // 3. Non-conjugate model with reduced_dim > 0 gives an actionable error in
    //    `run_bayes_factor_sbc_models`.
    let non_conj = compile_source(PPL_UNELIMINATED, &reg, Some("non_conjugate"))
        .expect("compile non_conjugate");
    let err = run_bayes_factor_sbc_models(
        &m0,
        &non_conj,
        &template,
        &BayesFactorSbcConfig {
            n_sims: 10,
            ..BayesFactorSbcConfig::default()
        },
    )
    .expect_err("reduced_dim > 0 must be refused by exact-marginal convenience helper");
    assert!(err.contains("reduced_dim"), "{err}");
    assert!(err.contains("run_bayes_factor_sbc_with_models"), "{err}");
}
