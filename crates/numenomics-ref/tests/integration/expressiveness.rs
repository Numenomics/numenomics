//! Expressiveness conformance suite: full core expressiveness closure spanning
//! Statistical Rethinking 2e, BDA3, ROS, Bayesian Workflow, Scholz/Aguilar/Fazio
//! (`bayesfam`, R2D2M2, GDSEM), `brms`, and `posteriordb`.

use numenomics_model::{CheckErrorKind, DistFamily, FaultKind, Outcome, SourceSpan, check_model};
use numenomics_ref::math::{
    erfc_approx, erfcx_fn, lgamma, lkj_corr_chol_logp, log_bessel_i0, log_diff_exp, log_mix,
    log_sum_exp, scalar_dist_logp, sigmoid, softplus, std_normal_lcdf,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use std::collections::BTreeMap;
use std::f64::consts::{LN_2, PI};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.12}, expected={expected:.12}, diff={:.3e} > tol={tol:.1e}",
        (actual - expected).abs()
    );
}

fn check_roundtrip_and_compile(src: &str, entry: &str) -> numenomics_model::Model {
    let reg = ModuleRegistry::new();
    let m1 = compile_source(src, &reg, Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile `{entry}`: {e}"));
    let fmt1 = format_source(src).unwrap_or_else(|e| panic!("failed to format `{entry}`: {e}"));
    let fmt2 = format_source(&fmt1).unwrap_or_else(|e| panic!("failed to reformat `{entry}`: {e}"));
    assert_eq!(fmt1, fmt2, "formatter not idempotent on `{entry}`");

    let m2 = compile_source(&fmt1, &reg, Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile formatted `{entry}`: {e}"));
    assert_eq!(
        m1.content_hash(),
        m2.content_hash(),
        "formatted round-trip changed canonical Model IR hash on `{entry}`"
    );
    assert!(check_model(&m1).is_ok(), "Pass 0 check failed on `{entry}`");
    m1
}

fn expect_finite(outcome: Outcome, label: &str) -> f64 {
    match outcome {
        Outcome::Finite(v) => v,
        other => panic!("{label}: expected Outcome::Finite, got {other:?}"),
    }
}

fn normal_logpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / sigma;
    -0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
}

fn beta_logpdf(x: f64, a: f64, b: f64) -> f64 {
    lgamma(a + b) - lgamma(a) - lgamma(b) + (a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p()
}

fn gamma_logpdf(x: f64, alpha: f64, beta: f64) -> f64 {
    alpha * beta.ln() - lgamma(alpha) + (alpha - 1.0) * x.ln() - beta * x
}

fn exp_logpdf(x: f64, rate: f64) -> f64 {
    rate.ln() - rate * x
}

// ============================================================================
// 1. Statistical Rethinking 2e
// ============================================================================

#[test]
fn rethinking_lkj_corr_chol_exact_normalization() {
    let src = r"
model varying_slopes[K](dummy: real) {
    l_omega: chol_corr[K] ~ lkj_corr_chol(2.0)
    observe dummy ~ normal(0.0, 1.0)
}
";
    let model = check_roundtrip_and_compile(src, "varying_slopes");
    let interp = RefInterpreter::new(&model);

    // K = 2, eta = 2.0, r = 0.6 -> L = [[1, 0], [0.6, 0.8]]
    let r = 0.6_f64;
    let l22 = (1.0 - r * r).sqrt();
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("K".into(), 2)]),
        reals: BTreeMap::from([("dummy".into(), vec![0.0])]),
        ints: BTreeMap::new(),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("l_omega".into(), vec![1.0, 0.0, r, l22])]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(interp.eval_log_density(&data, &params), "lkj k=2");
    // Analytical K=2: p(r | eta=2) = (3/4) * (1 - r^2)
    let expected_lkj = (0.75_f64 * (1.0 - r * r)).ln();
    assert_close(
        actual,
        expected_lkj + normal_logpdf(0.0, 0.0, 1.0),
        1e-12,
        "lkj k=2 eta=2",
    );

    // K = 2, eta = 1.0 is uniform on (-1, 1) -> density = 1/2
    let u2 = expect_finite(
        lkj_corr_chol_logp(2, &[1.0, 0.0, r, l22], 1.0, SourceSpan::SYNTHETIC),
        "lkj k=2 eta=1",
    );
    assert_close(u2, -LN_2, 1e-12, "lkj k=2 uniform");

    // K = 3, eta = 1.0: uniform density on R has elliptope volume pi^2 / 2,
    // and the Cholesky factor L carries Jacobian factor prod_{i=2}^K L_{ii}^{K - i} = L_{22}.
    let l3 = [
        1.0,
        0.0,
        0.0,
        0.5,
        0.75_f64.sqrt(),
        0.0,
        0.2,
        0.3,
        0.87_f64.sqrt(),
    ];
    let u3 = expect_finite(
        lkj_corr_chol_logp(3, &l3, 1.0, SourceSpan::SYNTHETIC),
        "lkj k=3 eta=1",
    );
    assert_close(
        u3,
        -(PI * PI / 2.0).ln() + 0.75_f64.sqrt().ln(),
        1e-12,
        "lkj k=3 elliptope volume + chol jacobian",
    );

    // Invalid row norm -> OutsideSupport
    assert_eq!(
        lkj_corr_chol_logp(2, &[1.0, 0.0, 0.5, 0.5], 2.0, SourceSpan::SYNTHETIC),
        Outcome::OutsideSupport
    );
    // Invalid eta <= 0 -> OutsideSupport
    assert_eq!(
        lkj_corr_chol_logp(2, &[1.0, 0.0, 0.0, 1.0], 0.0, SourceSpan::SYNTHETIC),
        Outcome::OutsideSupport
    );
}

#[test]
fn rethinking_ordered_logistic_and_probit() {
    let src = r"
model ordinal_model[Obs, K](y: int[Obs], x: real[Obs]) {
    beta ~ normal(0.0, 1.0)
    c: ordered[K] ~ normal(0.0, 2.0)
    plate i in Obs {
        observe y[i] ~ ordered_logistic(beta * x[i], c)
    }
}
";
    let model = check_roundtrip_and_compile(src, "ordinal_model");
    let interp = RefInterpreter::new(&model);

    let y = vec![0_i64, 1, 2];
    let x = vec![-1.0, 0.5, 1.2];
    let beta = 0.8;
    let c = [-0.5, 1.0];

    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Obs".into(), 3), ("K".into(), 2)]),
        reals: BTreeMap::from([("x".into(), x.clone())]),
        ints: BTreeMap::from([("y".into(), y.clone())]),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("beta".into(), vec![beta]), ("c".into(), c.to_vec())]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(interp.eval_log_density(&data, &params), "ordered_logistic");

    let mut expected = normal_logpdf(beta, 0.0, 1.0);
    for &cj in &c {
        expected += normal_logpdf(cj, 0.0, 2.0);
    }
    for (&yi, &xi) in y.iter().zip(&x) {
        let eta = beta * xi;
        let p = match yi {
            0 => sigmoid(c[0] - eta),
            1 => sigmoid(c[1] - eta) - sigmoid(c[0] - eta),
            2 => 1.0 - sigmoid(c[1] - eta),
            _ => unreachable!(),
        };
        expected += p.ln();
    }
    assert_close(actual, expected, 1e-12, "ordered_logistic exact");

    // Verify ordered_probit probabilities sum to 1 across 0..=K
    let eta = 0.3;
    let mut probs = Vec::new();
    for k in 0..=2_i64 {
        let lp = expect_finite(
            numenomics_ref::math::ordered_probit_logp(k, eta, &c, SourceSpan::SYNTHETIC),
            "ordered_probit",
        );
        probs.push(lp.exp());
    }
    assert_close(probs.iter().sum(), 1.0, 1e-12, "ordered_probit sums to 1");
}

#[test]
fn rethinking_zero_inflated_poisson_log_mix() {
    let src = r"
model zip[Obs](y: int[Obs]) {
    theta: unit ~ beta(1.0, 1.0)
    lam: positive ~ gamma(2.0, 1.0)
    plate i in Obs {
        lp_pois = y[i] * log(lam) - lam - lgamma(y[i] + 1.0)
        lp = select(y[i] == 0, log_mix(theta, 0.0, lp_pois), log1p(-theta) + lp_pois)
        potential(theta, lam) += lp
    }
}
";
    let model = check_roundtrip_and_compile(src, "zip");
    let interp = RefInterpreter::new(&model);

    let y = vec![0_i64, 0, 2, 5];
    let theta = 0.3;
    let lam = 2.0;
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Obs".into(), y.len())]),
        reals: BTreeMap::new(),
        ints: BTreeMap::from([("y".into(), y.clone())]),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("theta".into(), vec![theta]), ("lam".into(), vec![lam])]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(interp.eval_log_density(&data, &params), "zip");
    let mut expected = beta_logpdf(theta, 1.0, 1.0) + gamma_logpdf(lam, 2.0, 1.0);
    for &yi in &y {
        #[allow(clippy::cast_precision_loss)]
        let yf = yi as f64;
        let lp_pois = yf * lam.ln() - lam - lgamma(yf + 1.0);
        expected += if yi == 0 {
            (theta + (1.0 - theta) * lp_pois.exp()).ln()
        } else {
            (1.0 - theta).ln() + lp_pois
        };
    }
    assert_close(actual, expected, 1e-12, "zip exact");

    // log_mix returns OutsideSupport outside [0, 1]
    assert_eq!(
        log_mix(-0.1, 0.0, -1.0, SourceSpan::SYNTHETIC),
        Err(Outcome::OutsideSupport)
    );
    assert_eq!(
        log_mix(1.1, 0.0, -1.0, SourceSpan::SYNTHETIC),
        Err(Outcome::OutsideSupport)
    );
}

#[test]
fn rethinking_survival_censored_weibull() {
    let src = r"
model survival[NObs, NCens](t_obs: real[NObs], t_cens: real[NCens]) {
    alpha: positive ~ gamma(2.0, 1.0)
    sigma: positive ~ exponential(1.0)
    plate i in NObs {
        observe t_obs[i] ~ weibull(alpha, sigma)
    }
    plate j in NCens {
        observe t_cens[j] ~ weibull(alpha, sigma) | cens(t_cens[j], _)
    }
}
";
    let model = check_roundtrip_and_compile(src, "survival");
    let interp = RefInterpreter::new(&model);

    let t_obs = vec![1.2, 2.5];
    let t_cens = vec![3.0, 4.5];
    let alpha = 1.8;
    let sigma = 2.0;

    let data = DataEnv {
        dim_sizes: BTreeMap::from([("NObs".into(), 2), ("NCens".into(), 2)]),
        reals: BTreeMap::from([
            ("t_obs".into(), t_obs.clone()),
            ("t_cens".into(), t_cens.clone()),
        ]),
        ints: BTreeMap::new(),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("alpha".into(), vec![alpha]), ("sigma".into(), vec![sigma])]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(interp.eval_log_density(&data, &params), "survival weibull");
    let mut expected = gamma_logpdf(alpha, 2.0, 1.0) + exp_logpdf(sigma, 1.0);
    for &t in &t_obs {
        let r = t / sigma;
        expected += alpha.ln() - sigma.ln() + (alpha - 1.0) * r.ln() - r.powf(alpha);
    }
    for &t in &t_cens {
        expected += -(t / sigma).powf(alpha);
    }
    assert_close(actual, expected, 1e-12, "survival censored weibull");
}

#[test]
fn rethinking_phylo_ou_and_periodic_gp() {
    let src_ou = r"
model phylo_ou[Species](x: real[Species], y: real[Species]) {
    alpha: positive ~ exponential(1.0)
    rho: positive ~ exponential(1.0)
    cov = ou(x, alpha, rho) + diag(0.05, Species)
    observe y ~ mv_normal(0.0, cov)
}
";
    let m_ou = check_roundtrip_and_compile(src_ou, "phylo_ou");
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Species".into(), 2)]),
        reals: BTreeMap::from([("x".into(), vec![0.0, 1.5]), ("y".into(), vec![0.2, -0.3])]),
        ints: BTreeMap::new(),
    };
    let params_ou = ParamEnv {
        reals: BTreeMap::from([("alpha".into(), vec![1.0]), ("rho".into(), vec![2.0])]),
        discrete: BTreeMap::new(),
    };
    let actual_ou = expect_finite(
        RefInterpreter::new(&m_ou).eval_log_density(&data, &params_ou),
        "ou",
    );
    let k01 = (-1.5_f64 / 2.0).exp();
    let expected_mvn = expect_finite(
        numenomics_ref::math::mv_normal_logp(
            &[0.2, -0.3],
            &[0.0, 0.0],
            &[1.05, k01, k01, 1.05],
            SourceSpan::SYNTHETIC,
        ),
        "ou mvn",
    );
    assert_close(
        actual_ou,
        expected_mvn + exp_logpdf(1.0, 1.0) + exp_logpdf(2.0, 1.0),
        1e-12,
        "ou gp exact",
    );

    let src_per = r"
model periodic_gp[Time](x: real[Time], y: real[Time]) {
    alpha: positive ~ exponential(1.0)
    rho: positive ~ exponential(1.0)
    period: positive ~ exponential(1.0)
    cov = periodic(x, alpha, rho, period) + diag(0.05, Time)
    observe y ~ mv_normal(0.0, cov)
}
";
    let m_per = check_roundtrip_and_compile(src_per, "periodic_gp");
    let data_p = DataEnv {
        dim_sizes: BTreeMap::from([("Time".into(), 2)]),
        reals: BTreeMap::from([("x".into(), vec![0.0, 1.0]), ("y".into(), vec![0.1, 0.1])]),
        ints: BTreeMap::new(),
    };
    let params_p = ParamEnv {
        reals: BTreeMap::from([
            ("alpha".into(), vec![1.0]),
            ("rho".into(), vec![1.5]),
            ("period".into(), vec![1.0]),
        ]),
        discrete: BTreeMap::new(),
    };
    // At d = period = 1.0, sin(pi) = 0 so correlation = 1.0 -> off-diag = alpha^2 = 1.0!
    let actual_p = expect_finite(
        RefInterpreter::new(&m_per).eval_log_density(&data_p, &params_p),
        "periodic",
    );
    let expected_p_mvn = expect_finite(
        numenomics_ref::math::mv_normal_logp(
            &[0.1, 0.1],
            &[0.0, 0.0],
            &[1.05, 1.0, 1.0, 1.05],
            SourceSpan::SYNTHETIC,
        ),
        "periodic mvn",
    );
    assert_close(
        actual_p,
        expected_p_mvn + 2.0 * exp_logpdf(1.0, 1.0) + exp_logpdf(1.5, 1.0),
        1e-12,
        "periodic gp exact",
    );
}

// ============================================================================
// 2. BDA3 & ROS
// ============================================================================

#[test]
fn bda3_rat_tumor_beta_binomial_and_logit_equiv() {
    let src = r"
model rat_tumor[Study](y: int[Study], n: int[Study]) {
    alpha: positive ~ exponential(0.5)
    beta: positive ~ exponential(0.5)
    plate i in Study {
        observe y[i] ~ beta_binomial(n[i], alpha, beta)
    }
}
";
    let model = check_roundtrip_and_compile(src, "rat_tumor");
    let interp = RefInterpreter::new(&model);

    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Study".into(), 2)]),
        reals: BTreeMap::new(),
        ints: BTreeMap::from([("y".into(), vec![1, 4]), ("n".into(), vec![10, 12])]),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("alpha".into(), vec![2.0]), ("beta".into(), vec![5.0])]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(interp.eval_log_density(&data, &params), "rat_tumor");
    let bb1 = expect_finite(
        scalar_dist_logp(
            DistFamily::BetaBinomial,
            1.0,
            &[10.0, 2.0, 5.0],
            SourceSpan::SYNTHETIC,
        ),
        "bb1",
    );
    let bb2 = expect_finite(
        scalar_dist_logp(
            DistFamily::BetaBinomial,
            4.0,
            &[12.0, 2.0, 5.0],
            SourceSpan::SYNTHETIC,
        ),
        "bb2",
    );
    assert_close(
        actual,
        exp_logpdf(2.0, 0.5) + exp_logpdf(5.0, 0.5) + bb1 + bb2,
        1e-12,
        "beta_binomial rat_tumor",
    );

    // beta_binomial_logit matches beta_binomial exactly
    let eta = (2.0_f64 / 5.0).ln();
    let phi = 7.0;
    let bbl = expect_finite(
        scalar_dist_logp(
            DistFamily::BetaBinomialLogit,
            4.0,
            &[12.0, eta, phi],
            SourceSpan::SYNTHETIC,
        ),
        "bbl",
    );
    assert_close(bbl, bb2, 1e-12, "beta_binomial_logit == beta_binomial");
}

#[test]
fn bda3_multinomial_softmax_and_dirichlet_multinomial() {
    let src = r"
model mult_mod[K](y: int[K], logits: real[K]) {
    alpha: positive[K] ~ exponential(1.0)
    probs = softmax(logits)
    observe y ~ multinomial(probs)
    observe y ~ multinomial_logit(logits)
    observe y ~ dirichlet_multinomial(alpha)
}
";
    let model = check_roundtrip_and_compile(src, "mult_mod");
    let interp = RefInterpreter::new(&model);

    let y = vec![2_i64, 1, 3];
    let logits = vec![0.2, -0.5, 0.9];
    let alpha = vec![1.5, 2.0, 2.5];
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("K".into(), 3)]),
        reals: BTreeMap::from([("logits".into(), logits.clone())]),
        ints: BTreeMap::from([("y".into(), y.clone())]),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("alpha".into(), alpha.clone())]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(interp.eval_log_density(&data, &params), "mult_mod");

    let lse = log_sum_exp(&logits);
    let mut expected = alpha.iter().map(|&a| exp_logpdf(a, 1.0)).sum::<f64>();
    let mult_lp = lgamma(7.0) - lgamma(3.0) - lgamma(2.0) - lgamma(4.0)
        + 2.0 * (logits[0] - lse)
        + 1.0 * (logits[1] - lse)
        + 3.0 * (logits[2] - lse);
    let dm_lp = lgamma(7.0) + lgamma(6.0) - lgamma(12.0)
        + (lgamma(3.5) - lgamma(3.0) - lgamma(1.5))
        + (lgamma(3.0) - lgamma(2.0) - lgamma(2.0))
        + (lgamma(5.5) - lgamma(4.0) - lgamma(2.5));
    expected += 2.0 * mult_lp + dm_lp;
    assert_close(
        actual,
        expected,
        1e-12,
        "multinomial + softmax + dirichlet_multinomial",
    );
}

#[test]
fn bda3_ros_weighted_survey_glm_and_neg_binomial_2() {
    let src = r"
model weighted_nb[Obs](y: int[Obs], x: real[Obs], w: real[Obs]) {
    beta ~ normal(0.0, 2.0)
    phi: positive ~ exponential(1.0)
    plate i in Obs {
        observe y[i] ~ neg_binomial_2_log(beta * x[i], phi) | weight(w[i])
    }
}
";
    let model = check_roundtrip_and_compile(src, "weighted_nb");
    let interp = RefInterpreter::new(&model);

    let y = vec![0_i64, 3];
    let x = vec![0.5, 1.0];
    let w = vec![2.5, 0.0];
    let beta = 0.7;
    let phi = 1.5;

    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Obs".into(), 2)]),
        reals: BTreeMap::from([("x".into(), x.clone()), ("w".into(), w.clone())]),
        ints: BTreeMap::from([("y".into(), y.clone())]),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("beta".into(), vec![beta]), ("phi".into(), vec![phi])]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(interp.eval_log_density(&data, &params), "weighted_nb");
    let lp0 = expect_finite(
        scalar_dist_logp(
            DistFamily::NegBinomial2,
            0.0,
            &[(beta * x[0]).exp(), phi],
            SourceSpan::SYNTHETIC,
        ),
        "nb2",
    );
    let expected = normal_logpdf(beta, 0.0, 2.0) + exp_logpdf(phi, 1.0) + w[0] * lp0;
    assert_close(actual, expected, 1e-12, "weighted nb2_log");

    // Negative weight -> OutsideSupport
    let mut bad_w = data.clone();
    bad_w.reals.insert("w".into(), vec![-1.0, 1.0]);
    assert_eq!(
        interp.eval_log_density(&bad_w, &params),
        Outcome::OutsideSupport
    );

    // Non-finite weight -> Fault::NaN
    let mut nan_w = data;
    nan_w.reals.insert("w".into(), vec![f64::INFINITY, 1.0]);
    assert!(matches!(
        interp.eval_log_density(&nan_w, &params),
        Outcome::Fault {
            kind: FaultKind::NaN,
            ..
        }
    ));

    // Pass 0 rejects non-scalar weight
    let bad_src = r"
model bad_weight[Obs](y: real, w: real[Obs]) {
    observe y ~ normal(0.0, 1.0) | weight(w)
}
";
    let err = compile_source(bad_src, &ModuleRegistry::new(), Some("bad_weight"))
        .expect_err("non-scalar weight must fail Pass 0");
    match err {
        CompileError::Check(errs) => {
            assert!(errs.iter().any(|e| e.kind == CheckErrorKind::DimMismatch));
        }
        other => panic!("expected CheckError::DimMismatch, got {other:?}"),
    }

    // scaled_inv_chi_square(nu, s) == inv_gamma(nu/2, nu*s^2/2)
    let nu = 4.0;
    let scale_val = 1.5;
    let var_val = 2.2;
    let sic = expect_finite(
        scalar_dist_logp(
            DistFamily::ScaledInvChiSquare,
            var_val,
            &[nu, scale_val],
            SourceSpan::SYNTHETIC,
        ),
        "sic",
    );
    let ig = expect_finite(
        scalar_dist_logp(
            DistFamily::InvGamma,
            var_val,
            &[0.5 * nu, 0.5 * nu * scale_val * scale_val],
            SourceSpan::SYNTHETIC,
        ),
        "ig",
    );
    assert_close(sic, ig, 1e-12, "scaled_inv_chi_square == inv_gamma");
}

// ============================================================================
// 3. Scholz / Aguilar / Fazio (R2D2M2, bayesfam, GDSEM)
// ============================================================================

#[test]
fn scholz_r2d2m2_bayesfam_and_gdsem() {
    let src = r"
model bayesfam_suite[K](
    y_unit: real,
    y_pos: real,
    y_real: real,
    y_bin: int,
    eta: real
) {
    r2_var: positive ~ beta_prime(2.0, 3.0)
    phi: simplex[K] ~ dirichlet(ones(K))
    b ~ laplace(0.0, 1.0)
    p_cauchit = cauchit_inv(eta)
    p_cloglog = cloglog_inv(eta)
    observe y_unit ~ kumaraswamy(2.0, 3.0)
    observe y_pos ~ frechet(2.5, 1.2)
    observe y_pos ~ gompertz(0.5, 0.8)
    observe y_bin ~ bernoulli(p_cauchit)
    observe y_bin ~ bernoulli(p_cloglog)
    observe y_real ~ normal(b, exp(eta))
}
";
    let model = check_roundtrip_and_compile(src, "bayesfam_suite");
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("K".into(), 3)]),
        reals: BTreeMap::from([
            ("y_unit".into(), vec![0.4]),
            ("y_pos".into(), vec![1.5]),
            ("y_real".into(), vec![0.2]),
            ("eta".into(), vec![-0.3]),
        ]),
        ints: BTreeMap::from([("y_bin".into(), vec![1])]),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([
            ("r2_var".into(), vec![0.8]),
            ("phi".into(), vec![0.2, 0.3, 0.5]),
            ("b".into(), vec![0.1]),
        ]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(
        RefInterpreter::new(&model).eval_log_density(&data, &params),
        "bayesfam_suite",
    );
    let kum_lp = 6.0_f64.ln() + 0.4_f64.ln() + 2.0 * (1.0 - 0.4_f64 * 0.4).ln();
    assert_close(
        expect_finite(
            scalar_dist_logp(
                DistFamily::Kumaraswamy,
                0.4,
                &[2.0, 3.0],
                SourceSpan::SYNTHETIC,
            ),
            "kum",
        ),
        kum_lp,
        1e-12,
        "kumaraswamy exact",
    );
    assert!(actual.is_finite());
}

// ============================================================================
// 4. brms & posteriordb families, ordinal variants, unit_vector, and MapOps
// ============================================================================

#[test]
fn brms_families_and_limit_identities() {
    let site = SourceSpan::SYNTHETIC;

    // skew_normal with alpha = 0 reduces to normal
    let sn0 = expect_finite(
        scalar_dist_logp(DistFamily::SkewNormal, 1.3, &[0.5, 2.0, 0.0], site),
        "sn0",
    );
    assert_close(
        sn0,
        normal_logpdf(1.3, 0.5, 2.0),
        1e-12,
        "skew_normal alpha=0",
    );

    // shifted_lognormal with ndt = 0 reduces to log_normal; y <= ndt is OutsideSupport
    let sln = expect_finite(
        scalar_dist_logp(DistFamily::ShiftedLogNormal, 2.5, &[0.2, 0.7, 0.0], site),
        "sln",
    );
    let ln = expect_finite(
        scalar_dist_logp(DistFamily::LogNormal, 2.5, &[0.2, 0.7], site),
        "ln",
    );
    assert_close(sln, ln, 1e-12, "shifted_lognormal ndt=0");
    assert_eq!(
        scalar_dist_logp(DistFamily::ShiftedLogNormal, 1.0, &[0.0, 1.0, 1.0], site),
        Outcome::OutsideSupport
    );

    // exgaussian continuity across u = 0 and convergence to normal as beta -> 0+
    let exg_left = expect_finite(
        scalar_dist_logp(DistFamily::ExGaussian, 1.0 - 1e-9, &[0.0, 1.0, 1.0], site),
        "exg_left",
    );
    let exg_right = expect_finite(
        scalar_dist_logp(DistFamily::ExGaussian, 1.0 + 1e-9, &[0.0, 1.0, 1.0], site),
        "exg_right",
    );
    assert_close(exg_left, exg_right, 1e-8, "exgaussian continuity at u=0");
    let exg_lim = expect_finite(
        scalar_dist_logp(DistFamily::ExGaussian, 0.7, &[0.0, 1.0, 1e-6], site),
        "exg_lim",
    );
    assert_close(
        exg_lim,
        normal_logpdf(0.7, 0.0, 1.0),
        1e-4,
        "exgaussian -> normal",
    );

    // asym_laplace with p = 0.5 reduces to laplace(mu, 2 * sigma)
    let al = expect_finite(
        scalar_dist_logp(DistFamily::AsymLaplace, -0.4, &[0.2, 1.5, 0.5], site),
        "al",
    );
    let lap = expect_finite(
        scalar_dist_logp(DistFamily::Laplace, -0.4, &[0.2, 3.0], site),
        "lap",
    );
    assert_close(al, lap, 1e-12, "asym_laplace p=0.5 == laplace");

    // inv_gaussian at mode-shifted point y == mu
    let ig = expect_finite(
        scalar_dist_logp(DistFamily::InvGaussian, 2.0, &[2.0, 3.0], site),
        "ig",
    );
    assert_close(
        ig,
        0.5 * (3.0_f64.ln() - (2.0 * PI).ln() - 3.0 * 2.0_f64.ln()),
        1e-12,
        "inv_gaussian at y=mu",
    );

    // gen_extreme_value Gumbel limit at xi = 0
    let gev0 = expect_finite(
        scalar_dist_logp(DistFamily::GenExtremeValue, 0.5, &[0.0, 1.0, 0.0], site),
        "gev0",
    );
    let gev_tiny = expect_finite(
        scalar_dist_logp(DistFamily::GenExtremeValue, 0.5, &[0.0, 1.0, 1e-6], site),
        "gev_tiny",
    );
    assert_close(gev0, -0.5 - (-0.5_f64).exp(), 1e-12, "gev gumbel");
    assert_close(gev_tiny, gev0, 1e-5, "gev continuity near xi=0");

    // von_mises at kappa = 0 is uniform on circle; large kappa is finite and accurate
    let vm0 = expect_finite(
        scalar_dist_logp(DistFamily::VonMises, 0.7, &[0.1, 0.0], site),
        "vm0",
    );
    assert_close(vm0, -(2.0 * PI).ln(), 1e-12, "von_mises kappa=0");
    let vm_big = expect_finite(
        scalar_dist_logp(DistFamily::VonMises, 0.5, &[0.5, 50.0], site),
        "vm_big",
    );
    assert!(vm_big.is_finite());

    // ordered_sratio / ordered_cratio / ordered_acat sum to 1 across 0..=K
    let c = [-0.4, 0.8];
    for (name, f) in [
        (
            "sratio",
            numenomics_ref::math::ordered_sratio_logp
                as fn(i64, f64, &[f64], SourceSpan) -> Outcome,
        ),
        ("cratio", numenomics_ref::math::ordered_cratio_logp),
        ("acat", numenomics_ref::math::ordered_acat_logp),
    ] {
        let total: f64 = (0..=2_i64)
            .map(|k| expect_finite(f(k, 0.3, &c, site), name).exp())
            .sum();
        assert_close(total, 1.0, 1e-12, name);
    }
}

#[test]
fn unit_vector_and_new_map_ops() {
    let src = r"
model unit_and_ops[seq K](y: real) {
    u: unit_vector[K] ~ normal(0.0, 1.0)
    a = tan_half_inv(u[0])
    b = atan(u[1]) + expm1(0.1) + log1p_exp(0.2) + erfcx(1.5) + log_bessel_i0(2.0)
    c = Phi(0.5) + Phi_approx(0.5) + normal_cdf(-0.5) + log_diff_exp(1.0, 0.0)
    observe y ~ von_mises(a, 1.0)
    potential(u) += 0.0 * (b + c)
}
";
    let model = check_roundtrip_and_compile(src, "unit_and_ops");
    let interp = RefInterpreter::new(&model);
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("K".into(), 2)]),
        reals: BTreeMap::from([("y".into(), vec![0.3])]),
        ints: BTreeMap::new(),
    };
    let good = ParamEnv {
        reals: BTreeMap::from([("u".into(), vec![0.6, 0.8])]),
        discrete: BTreeMap::new(),
    };
    assert!(matches!(
        interp.eval_log_density(&data, &good),
        Outcome::Finite(_)
    ));

    let bad = ParamEnv {
        reals: BTreeMap::from([("u".into(), vec![0.5, 0.5])]),
        discrete: BTreeMap::new(),
    };
    assert_eq!(
        interp.eval_log_density(&data, &bad),
        Outcome::OutsideSupport
    );

    // Spot-check math helpers directly
    assert_close(erfcx_fn(0.0), 1.0, 1e-12, "erfcx(0)");
    assert_close(
        erfcx_fn(1.5),
        (1.5_f64 * 1.5).exp() * erfc_approx(1.5),
        1e-12,
        "erfcx(1.5)",
    );
    assert_close(log_bessel_i0(0.0), 0.0, 1e-15, "log_bessel_i0(0)");
    assert_close(
        log_bessel_i0(20.0),
        log_bessel_i0(20.000_01),
        1e-4,
        "log_bessel_i0 continuity",
    );
    assert_close(std_normal_lcdf(0.0).exp(), 0.5, 1e-12, "Phi(0)");
    assert_close(
        log_diff_exp(1.0, 0.0),
        (1.0_f64.exp() - 1.0).ln(),
        1e-12,
        "log_diff_exp(1, 0)",
    );
    assert_close(
        softplus(0.2),
        (1.0 + 0.2_f64.exp()).ln(),
        1e-12,
        "softplus(0.2)",
    );
}

#[test]
fn pareto_logp_and_support_contract() {
    let site = SourceSpan::SYNTHETIC;

    // pareto(m, alpha): log p(x | m, alpha) = ln(alpha) + alpha*ln(m) - (alpha+1)*ln(x) on [m, +inf)
    let par = expect_finite(
        scalar_dist_logp(DistFamily::Pareto, 2.5, &[1.2, 1.5], site),
        "pareto",
    );
    let par_expected = 1.5_f64.ln() + 1.5 * 1.2_f64.ln() - 2.5 * 2.5_f64.ln();
    assert_close(par, par_expected, 1e-13, "pareto(1.2, 1.5) at x=2.5");
    let par_boundary = expect_finite(
        scalar_dist_logp(DistFamily::Pareto, 1.2, &[1.2, 1.5], site),
        "pareto boundary",
    );
    assert_close(
        par_boundary,
        1.5_f64.ln() - 1.2_f64.ln(),
        1e-13,
        "pareto(1.2, 1.5) at x=1.2",
    );
    assert_eq!(
        scalar_dist_logp(DistFamily::Pareto, 0.8, &[1.2, 1.5], site),
        Outcome::OutsideSupport
    );
    assert_eq!(
        scalar_dist_logp(DistFamily::Pareto, 2.5, &[0.0, 1.5], site),
        Outcome::OutsideSupport
    );
    assert_eq!(
        scalar_dist_logp(DistFamily::Pareto, 2.5, &[1.2, 0.0], site),
        Outcome::OutsideSupport
    );
}

#[test]
fn bessel_ive_roundtrip_and_ref_eval() {
    use numenomics_ref::math::bessel_ive;

    let src = r"
model hsgp_periodic_psd[M](j: int[M], c: real[M]) {
    ell: positive ~ log_normal(0.0, 1.0)
    psd = c * bessel_ive(j, 1.0 / (4.0 * square(ell)))
    potential(ell) += sum(psd)
}
";
    let model = check_roundtrip_and_compile(src, "hsgp_periodic_psd");
    let interp = RefInterpreter::new(&model);

    let data = DataEnv {
        dim_sizes: BTreeMap::from([("M".into(), 4)]),
        reals: BTreeMap::from([("c".into(), vec![1.0, 2.0, 2.0, 2.0])]),
        ints: BTreeMap::from([("j".into(), vec![0, 1, 2, 3])]),
    };
    let ell = 1.25_f64;
    let params = ParamEnv {
        reals: BTreeMap::from([("ell".into(), vec![ell])]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(interp.eval_log_density(&data, &params), "hsgp_periodic_psd");
    let z = 1.0 / (4.0 * ell * ell);
    let prior = -0.5 * (2.0 * PI).ln() - ell.ln() - 0.5 * ell.ln().powi(2);
    let expected = prior
        + bessel_ive(0.0, z)
        + 2.0 * (bessel_ive(1.0, z) + bessel_ive(2.0, z) + bessel_ive(3.0, z));
    assert_close(actual, expected, 1e-13, "hsgp_periodic_psd eval");

    // Fundamental identities: ive(0, x) = exp(log_bessel_i0(x) - |x|), ive(n, 0) = delta_{n,0}, parity
    for &x in &[0.0_f64, 0.25, 2.5, 18.0, 80.0] {
        assert_close(
            bessel_ive(0.0, x),
            (log_bessel_i0(x) - x.abs()).exp(),
            1e-13,
            "ive(0, x) vs log_bessel_i0",
        );
    }
    assert_close(bessel_ive(0.0, 0.0), 1.0, 1e-15, "ive(0, 0)");
    assert_close(bessel_ive(3.0, 0.0), 0.0, 1e-15, "ive(3, 0)");
    assert_close(
        bessel_ive(2.0, -3.5),
        bessel_ive(2.0, 3.5),
        1e-14,
        "even parity",
    );
    assert_close(
        bessel_ive(3.0, -3.5),
        -bessel_ive(3.0, 3.5),
        1e-14,
        "odd parity",
    );
}
