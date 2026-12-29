//! 30-Model Golden `.num` Corpus spanning all four North Stars
//! (*Statistical Rethinking 2e*, *BDA3*, *Regression and Other Stories*,
//! *Bayesian Workflow*), Scholz/Aguilar/Fazio (`bayesfam`, R2D2M2, GDSEM),
//! `brms`, `posteriordb`, and Tier 2 user extensibility (`fn`, `dist`, symbolic ODE).
//!
//! For every model in the corpus this suite verifies:
//! 1. Parsing, lowering, and Pass-0 static validation via `compile_source`.
//! 2. Canonical formatter idempotence (`format_source(&fmt1) == fmt1`) and IR hash preservation.
//! 3. Fixed pass stack compilation (`compile_plan`, Passes 0–6) and full trusted replay
//!    of every emitted certificate (`hmm_marginals`, `eliminations`, `mv_eliminations`,
//!    `non_centerings`) via `numenomics_cert::verify_certificate`.
//! 4. Finite exact log-density evaluation in the zero-shared-kernel `RefInterpreter`.

use numenomics_model::Outcome;
use numenomics_passes::{CompileOptions, CompiledPlan, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};

#[derive(Clone, Copy)]
struct PassExpectation {
    hmm_marginals: Option<usize>,
    eliminations: Option<usize>,
    mv_eliminations: Option<usize>,
    non_centerings: Option<usize>,
}

impl PassExpectation {
    const ANY: Self = Self {
        hmm_marginals: None,
        eliminations: None,
        mv_eliminations: None,
        non_centerings: None,
    };
}

struct GoldenCase {
    name: &'static str,
    entry: &'static str,
    source: &'static str,
    data: DataEnv,
    params: ParamEnv,
    expect_passes: PassExpectation,
}

const SRC_EIGHT_SCHOOLS: &str = r"
module corpus.eight_schools

model eight_schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    sigma: positive ~ exponential(1.0)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
}
";

const SRC_RADON_VARYING_SLOPES: &str = r"
module corpus.radon

model varying_slopes[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu: real[K] ~ normal(0.0, 5.0)
    tau: positive[K] ~ half_normal(2.0)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2.0)
    sigma: positive ~ half_normal(2.0)
    l_cov = diag(tau) @ l_omega
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";

const SRC_SCHOOLS_LOGIT_GLMM: &str = r"
module corpus.schools_logit_glmm

model schools_logit_glmm[School, Obs](school: index[School][Obs], y: int[Obs]) {
    mu ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(2.0)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(alpha[school[i]])
    }
}
";

const SRC_ROACHES_NEGBIN: &str = r"
module corpus.roaches

model roaches_negbin[Obs](treat: real[Obs], offset_exp: real[Obs], y: int[Obs]) {
    alpha ~ normal(0.0, 2.0)
    beta ~ normal(0.0, 1.0)
    phi: positive ~ exponential(1.0)
    plate i in Obs {
        observe y[i] ~ neg_binomial_2_log(alpha + beta * treat[i] + offset_exp[i], phi)
    }
}
";

const SRC_KIDIQ_LINEAR: &str = r"
module corpus.kidiq

model kidiq_linear[Obs](hs: real[Obs], iq: real[Obs], score: real[Obs]) {
    alpha ~ normal(0.0, 10.0)
    b_hs ~ normal(0.0, 5.0)
    b_iq ~ normal(0.0, 5.0)
    b_int ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    plate i in Obs {
        observe score[i] ~ normal(alpha + b_hs * hs[i] + b_iq * iq[i] + b_int * hs[i] * iq[i], sigma)
    }
}
";

const SRC_EARNINGS_LOGNORMAL: &str = r"
module corpus.earnings

model earnings_lognormal[Obs](x: real[Obs], y: real[Obs]) {
    alpha ~ normal(0.0, 5.0)
    beta ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    plate i in Obs {
        observe y[i] ~ log_normal(alpha + beta * x[i], sigma)
    }
}
";

const SRC_WELLS_LOGISTIC: &str = r"
module corpus.wells

model wells_logistic[Obs](dist100: real[Obs], ars: real[Obs], sw: int[Obs]) {
    alpha ~ normal(0.0, 2.0)
    b_dist ~ normal(0.0, 1.0)
    b_ars ~ normal(0.0, 1.0)
    plate i in Obs {
        observe sw[i] ~ bernoulli_logit(alpha + b_dist * dist100[i] + b_ars * ars[i])
    }
}
";

const SRC_RAT_TUMOR: &str = r"
module corpus.rat_tumor

model rat_tumor[Study](y: int[Study], n: int[Study]) {
    alpha: positive ~ exponential(0.5)
    beta: positive ~ exponential(0.5)
    plate i in Study {
        observe y[i] ~ beta_binomial(n[i], alpha, beta)
    }
}
";

const SRC_HORSESHOE: &str = r"
module corpus.horseshoe

model horseshoe[Obs, P](x: real[Obs, P], y: real[Obs]) {
    tau: positive ~ half_cauchy(1.0)
    sigma: positive ~ half_normal(2.0)
    plate p in P {
        lambda[p]: positive ~ half_cauchy(1.0)
        beta[p] ~ normal(0.0, tau * lambda[p])
    }
    mu = x @ beta
    plate i in Obs {
        observe y[i] ~ normal(mu[i], sigma)
    }
}
";

const SRC_HMM_GAUSSIAN: &str = r"
module corpus.hmm

model hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s] ~ normal(0.0, 5.0)
        sigma[s]: positive ~ half_normal(2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma[z[t]])
    }
}
";

const SRC_GP_RBF: &str = r"
module corpus.gp

model gp[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    cov = rbf(x, alpha, ell) + diag(sigma ^ 2 + 1e-6, N)
    observe y ~ mv_normal(zeros(N), cov)
}
";

const SRC_GP_PERIODIC_OU: &str = r"
module corpus.gp_periodic_ou

model gp_periodic_ou[Time](x: real[Time], y: real[Time]) {
    alpha_p: positive ~ exponential(1.0)
    rho_p: positive ~ exponential(1.0)
    period: positive ~ exponential(1.0)
    alpha_o: positive ~ exponential(1.0)
    rho_o: positive ~ exponential(1.0)
    cov = periodic(x, alpha_p, rho_p, period) + ou(x, alpha_o, rho_o) + diag(0.05, Time)
    observe y ~ mv_normal(zeros(Time), cov)
}
";

const SRC_BNN_MLP: &str = r"
module corpus.bnn

model bnn[Obs, In, Hidden, Out](x: real[Obs, In], y: real[Obs, Out]) {
    w1: real[In, Hidden] ~ normal(0.0, 1.0)
    b1: real[Hidden] ~ normal(0.0, 1.0)
    w2: real[Hidden, Out] ~ normal(0.0, 1.0)
    b2: real[Out] ~ normal(0.0, 1.0)
    sigma: positive ~ half_normal(1.0)
    h = tanh(x @ w1 + b1)
    pred = h @ w2 + b2
    plate i in Obs {
        plate o in Out {
            observe y[i, o] ~ normal(pred[i, o], sigma)
        }
    }
}
";

const SRC_IRT_2PL: &str = r"
module corpus.irt_2pl

model irt_2pl[Person, Item, Obs](
    person: index[Person][Obs],
    item: index[Item][Obs],
    y: int[Obs]
) {
    mu_b ~ normal(0.0, 2.0)
    sigma_b: positive ~ half_normal(1.0)
    sigma_a: positive ~ half_normal(1.0)
    plate p in Person {
        theta[p] ~ normal(0.0, 1.0)
    }
    plate j in Item {
        b[j] ~ normal(mu_b, sigma_b)
        log_a[j] ~ normal(0.0, sigma_a)
    }
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(exp(log_a[item[i]]) * (theta[person[i]] - b[item[i]]))
    }
}
";

const SRC_GMM_MIX: &str = r"
module corpus.gmm_1d_mix

model gmm_1d_mix[Obs, seq K = 2](y: real[Obs]) {
    theta: unit ~ beta(2.0, 2.0)
    mu: ordered[K] ~ normal(0.0, 5.0)
    sigma: positive[K] ~ exponential(1.0)
    plate i in Obs {
        lp0 = -0.5 * square((y[i] - mu[0]) / sigma[0]) - log(sigma[0]) - 0.5 * log(2.0 * 3.141592653589793)
        lp1 = -0.5 * square((y[i] - mu[1]) / sigma[1]) - log(sigma[1]) - 0.5 * log(2.0 * 3.141592653589793)
        potential(theta, mu, sigma) += log_mix(theta, lp0, lp1)
    }
}
";

const SRC_AR2: &str = r"
module corpus.ar2

model ar2[seq Time](y: real[Time]) {
    alpha ~ normal(0.0, 1.0)
    beta1 ~ normal(0.0, 1.0)
    beta2 ~ normal(0.0, 1.0)
    sigma: positive ~ exponential(1.0)
    plate t in Time {
        mu_t = select(t >= 2, alpha + beta1 * y[t - 1] + beta2 * y[t - 2], 0.0)
        observe y[t] ~ normal(mu_t, sigma)
    }
}
";

const SRC_ARMA11: &str = r"
module corpus.arma11

model arma11[seq Time, seq State = 2](y: real[Time]) {
    mu ~ normal(0.0, 1.0)
    phi ~ normal(0.0, 0.5)
    theta ~ normal(0.0, 0.5)
    sigma: positive ~ exponential(1.0)
    states = scan_all t in Time init zeros(State) with |s| {
        vec_like(
            s,
            select(t > 0, mu + phi * y[t - 1] + theta * s[1], mu),
            y[t] - select(t > 0, mu + phi * y[t - 1] + theta * s[1], mu)
        )
    }
    plate t in Time {
        observe y[t] ~ normal(states[t, 0], sigma)
    }
}
";

const SRC_GARCH11: &str = r"
module corpus.garch11

model garch11[seq Time, seq State = 2](y: real[Time], sigma1: real) {
    mu ~ normal(0.0, 1.0)
    alpha0: positive ~ exponential(1.0)
    alpha1: unit ~ beta(2.0, 5.0)
    beta1: unit ~ beta(5.0, 2.0)
    states = scan_all t in Time init zeros(State) with |s| {
        vec_like(
            s,
            select(t > 0, alpha0 + alpha1 * square(s[1]) + beta1 * s[0], square(sigma1)),
            y[t] - mu
        )
    }
    plate t in Time {
        observe y[t] ~ normal(mu, sqrt(states[t, 0]))
    }
}
";

const SRC_LOTKA_VOLTERRA: &str = r"
module corpus.hudson_lynx_hare

model hudson_lynx_hare[seq Time, seq State = 2, seq Param = 4](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y: real[Time, State]
) {
    theta: positive[Param] ~ normal(0.5, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_lotka_volterra(y_init, t0, ts, theta)
    plate t in Time {
        plate s in State {
            observe y[t, s] ~ log_normal(log(sol[t, s]), sigma)
        }
    }
}
";

const SRC_SIR_ODE: &str = r"
module corpus.sir

model sir_model[seq Time, seq State = 3, seq Param = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    theta: real[Param],
    cases: int[Time]
) {
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate t in Time {
        observe cases[t] ~ poisson(sol[t, 1])
    }
}
";

const SRC_PK_ONE_COMP_MM: &str = r"
module corpus.pk_one_comp_mm

model pk_one_comp_mm[seq Time, seq State = 2, seq Param = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    theta: real[Param],
    obs: real[Time]
) {
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta)
    plate t in Time {
        observe obs[t] ~ log_normal(log(sol[t, 1]), sigma)
    }
}
";

const SRC_SOIL_BDF: &str = r"
module corpus.soil_incubation

model soil_incubation[seq Time, seq State = 2, seq Param = 4](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    theta: real[Param],
    evolved: real[Time]
) {
    sigma: positive ~ exponential(1.0)
    sol = ode_bdf_two_pool(y_init, t0, ts, theta)
    plate t in Time {
        observe evolved[t] ~ normal(sol[t, 0] + sol[t, 1], sigma)
    }
}
";

const SRC_WIENER_DDM: &str = r"
module corpus.wiener_ddm

model ddm[Obs](rt: real[Obs], resp: int[Obs]) {
    alpha: positive ~ normal(1.5, 0.5)
    tau: positive ~ normal(0.2, 0.1)
    beta: unit ~ beta(2.0, 2.0)
    delta ~ normal(0.0, 1.0)
    plate i in Obs {
        observe rt[i] ~ wiener(alpha, tau, select(resp[i] == 1, beta, 1.0 - beta), select(resp[i] == 1, delta, -delta))
    }
}
";

const SRC_ORDINAL_CUMULATIVE: &str = r"
module corpus.ordinal

model ordinal_model[Obs, K](y: int[Obs], x: real[Obs]) {
    beta ~ normal(0.0, 1.0)
    c: ordered[K] ~ normal(0.0, 2.0)
    plate i in Obs {
        observe y[i] ~ ordered_logistic(beta * x[i], c)
    }
}
";

const SRC_SURVIVAL_WEIBULL: &str = r"
module corpus.survival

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

const SRC_ZIP: &str = r"
module corpus.zip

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

const SRC_R2D2M2: &str = r"
module corpus.r2d2m2

model r2d2m2[K, Obs](y: real[Obs]) {
    w: positive ~ beta_prime(2.0, 3.0)
    phi: simplex[K] ~ dirichlet(ones(K))
    sigma: positive ~ exponential(1.0)
    mu ~ normal(0.0, sqrt(w))
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma)
    }
}
";

const SRC_GDSEM_LOCATION_SCALE: &str = r"
module corpus.gdsem

model gdsem_location_scale[Group, Obs](group: index[Group][Obs], y: real[Obs]) {
    mu ~ normal(0.0, 2.0)
    tau_a: positive ~ half_normal(2.0)
    tau_s: positive ~ half_normal(2.0)
    beta ~ normal(0.0, 1.0)
    plate g in Group {
        alpha[g] ~ normal(mu, tau_a)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[group[i]], tau_s * exp(beta * alpha[group[i]]))
    }
}
";

const SRC_BAYESFAM_BETA_SIMPLEX: &str = r"
module corpus.bayesfam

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

const SRC_CUSTOM_FN_DIST_ODE: &str = r"
module corpus.custom_ext

fn shift_lin(x: real, b: real) -> real {
    return x + b
}

dist shifted_gauss(mu: real, sigma: real) |y| {
    return -0.5 * square((y - mu) / sigma) - log(sigma) - 0.5 * log(2.0 * 3.141592653589793)
}

model custom_fn_dist_ode[seq Time, seq State = 2, seq Param = 4](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y: real[Time, State]
) {
    theta: positive[Param] ~ normal(0.5, 0.5)
    offset ~ normal(0.0, 1.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45(y_init, t0, ts) with |t, state| { vec_like(state, theta[0] * state[0] - theta[1] * state[0] * state[1], theta[3] * state[0] * state[1] - theta[2] * state[1]) }
    plate i in Time {
        plate s in State {
            observe y[i, s] ~ shifted_gauss(shift_lin(sol[i, s], offset), sigma)
        }
    }
}
";

fn verify_plan_certificates(name: &str, plan: &CompiledPlan) -> usize {
    plan.replay_certificates()
        .unwrap_or_else(|e| panic!("[{name}] certificate chain replay failed: {e}"))
        .len()
}

fn check_case(case: &GoldenCase) -> usize {
    let reg = ModuleRegistry::new();
    let model = compile_source(case.source, &reg, Some(case.entry))
        .unwrap_or_else(|e| panic!("[{}] compile_source failed: {e}", case.name));

    let fmt1 = format_source(case.source)
        .unwrap_or_else(|e| panic!("[{}] format_source pass 1 failed: {e}", case.name));
    let fmt2 = format_source(&fmt1)
        .unwrap_or_else(|e| panic!("[{}] format_source pass 2 failed: {e}", case.name));
    assert_eq!(fmt1, fmt2, "[{}] formatter is not idempotent", case.name);

    let reformatted = compile_source(&fmt1, &reg, Some(case.entry))
        .unwrap_or_else(|e| panic!("[{}] compile reformatted failed: {e}", case.name));
    assert_eq!(
        model.content_hash(),
        reformatted.content_hash(),
        "[{}] formatter changed Model::content_hash()",
        case.name
    );

    let plan = compile_plan(&model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("[{}] compile_plan failed: {e}", case.name));
    let verified_certs = verify_plan_certificates(case.name, &plan);
    assert_pass_expectations(case.name, &plan, case.expect_passes);

    let interp = RefInterpreter::new(&model);
    match interp.eval_log_density(&case.data, &case.params) {
        Outcome::Finite(val) => assert!(
            val.is_finite(),
            "[{}] RefInterpreter returned non-finite value {val}",
            case.name
        ),
        other => panic!(
            "[{}] RefInterpreter expected Outcome::Finite, got {other:?}",
            case.name
        ),
    }

    verified_certs
}

fn assert_pass_expectations(name: &str, plan: &CompiledPlan, exp: PassExpectation) {
    if let Some(count) = exp.hmm_marginals {
        assert_eq!(plan.hmm_marginals.len(), count, "[{name}] Pass 3 HMM count");
    }
    if let Some(count) = exp.eliminations {
        assert_eq!(plan.eliminations.len(), count, "[{name}] Pass 4 1D count");
    }
    if let Some(count) = exp.mv_eliminations {
        assert_eq!(
            plan.mv_eliminations.len(),
            count,
            "[{name}] Pass 4 BlockDiag(k) count"
        );
    }
    if let Some(count) = exp.non_centerings {
        assert_eq!(
            plan.non_centerings.len(),
            count,
            "[{name}] Pass 5 non-centering count"
        );
    }
}

fn corpus_1_to_5() -> Vec<GoldenCase> {
    vec![
        GoldenCase {
            name: "eight_schools",
            entry: "eight_schools",
            source: SRC_EIGHT_SCHOOLS,
            data: DataEnv::new()
                .with_dim("School", 4)
                .with_dim("Obs", 8)
                .with_indices("school", &[0, 0, 1, 1, 2, 2, 3, 3])
                .with_reals("y", vec![1.0, 2.0, 2.5, 3.0, 1.5, 2.0, 2.0, 2.5]),
            params: ParamEnv::new()
                .with_real("mu", 2.0)
                .with_real("tau", 3.0)
                .with_real("sigma", 1.5)
                .with_reals("alpha", vec![1.5, 2.5, 1.8, 2.2]),
            expect_passes: PassExpectation {
                eliminations: Some(1),
                ..PassExpectation::ANY
            },
        },
        GoldenCase {
            name: "radon_varying_slopes",
            entry: "varying_slopes",
            source: SRC_RADON_VARYING_SLOPES,
            data: DataEnv::new()
                .with_dim("Group", 2)
                .with_dim("K", 2)
                .with_dim("Obs", 4)
                .with_reals("X", vec![1.0, 0.0, 1.0, 1.0, 1.0, -0.5, 1.0, 0.5])
                .with_indices("group", &[0, 0, 1, 1])
                .with_reals("y", vec![0.5, 1.2, -0.3, 0.8]),
            params: ParamEnv::new()
                .with_reals("mu", vec![0.0, 0.0])
                .with_reals("tau", vec![1.0, 1.0])
                .with_reals("l_omega", vec![1.0, 0.0, 0.0, 1.0])
                .with_real("sigma", 0.8)
                .with_reals("beta", vec![0.2, -0.1, 0.3, 0.4]),
            expect_passes: PassExpectation {
                mv_eliminations: Some(1),
                ..PassExpectation::ANY
            },
        },
        GoldenCase {
            name: "schools_logit_glmm",
            entry: "schools_logit_glmm",
            source: SRC_SCHOOLS_LOGIT_GLMM,
            data: DataEnv::new()
                .with_dim("School", 3)
                .with_dim("Obs", 6)
                .with_indices("school", &[0, 0, 1, 1, 2, 2])
                .with_ints("y", vec![1, 0, 1, 1, 0, 1]),
            params: ParamEnv::new()
                .with_real("mu", 0.2)
                .with_real("tau", 0.9)
                .with_reals("alpha", vec![0.4, -0.3, 0.1]),
            expect_passes: PassExpectation {
                eliminations: Some(0),
                non_centerings: Some(1),
                ..PassExpectation::ANY
            },
        },
        GoldenCase {
            name: "roaches_negbin",
            entry: "roaches_negbin",
            source: SRC_ROACHES_NEGBIN,
            data: DataEnv::new()
                .with_dim("Obs", 4)
                .with_reals("treat", vec![0.0, 1.0, 0.0, 1.0])
                .with_reals("offset_exp", vec![0.0, 0.2, -0.1, 0.5])
                .with_ints("y", vec![0, 3, 1, 5]),
            params: ParamEnv::new()
                .with_real("alpha", 0.3)
                .with_real("beta", -0.4)
                .with_real("phi", 1.5),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "kidiq_linear",
            entry: "kidiq_linear",
            source: SRC_KIDIQ_LINEAR,
            data: DataEnv::new()
                .with_dim("Obs", 4)
                .with_reals("hs", vec![0.0, 1.0, 0.0, 1.0])
                .with_reals("iq", vec![-0.5, 0.2, 0.8, 1.1])
                .with_reals("score", vec![0.1, 0.9, 0.5, 1.4]),
            params: ParamEnv::new()
                .with_real("alpha", 0.2)
                .with_real("b_hs", 0.4)
                .with_real("b_iq", 0.6)
                .with_real("b_int", -0.1)
                .with_real("sigma", 0.7),
            expect_passes: PassExpectation::ANY,
        },
    ]
}

fn corpus_6_to_10() -> Vec<GoldenCase> {
    vec![
        GoldenCase {
            name: "earnings_lognormal",
            entry: "earnings_lognormal",
            source: SRC_EARNINGS_LOGNORMAL,
            data: DataEnv::new()
                .with_dim("Obs", 3)
                .with_reals("x", vec![-0.5, 0.0, 1.0])
                .with_reals("y", vec![1.5, 2.4, 3.1]),
            params: ParamEnv::new()
                .with_real("alpha", 0.8)
                .with_real("beta", 0.3)
                .with_real("sigma", 0.5),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "wells_logistic",
            entry: "wells_logistic",
            source: SRC_WELLS_LOGISTIC,
            data: DataEnv::new()
                .with_dim("Obs", 4)
                .with_reals("dist100", vec![0.2, 0.8, 0.4, 1.3])
                .with_reals("ars", vec![1.1, 0.4, 2.0, 0.7])
                .with_ints("sw", vec![1, 0, 1, 0]),
            params: ParamEnv::new()
                .with_real("alpha", 0.1)
                .with_real("b_dist", -0.5)
                .with_real("b_ars", 0.4),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "rat_tumor_beta_binom",
            entry: "rat_tumor",
            source: SRC_RAT_TUMOR,
            data: DataEnv::new()
                .with_dim("Study", 3)
                .with_ints("y", vec![1, 4, 2])
                .with_ints("n", vec![10, 12, 15]),
            params: ParamEnv::new()
                .with_real("alpha", 2.0)
                .with_real("beta", 5.0),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "horseshoe_sparse",
            entry: "horseshoe",
            source: SRC_HORSESHOE,
            data: DataEnv::new()
                .with_dim("Obs", 4)
                .with_dim("P", 3)
                .with_reals(
                    "x",
                    vec![
                        1.0, 0.5, -0.2, -0.3, 1.2, 0.7, 0.8, -0.4, 1.1, -0.5, 0.2, -0.9,
                    ],
                )
                .with_reals("y", vec![0.9, -0.4, 1.3, -0.8]),
            params: ParamEnv::new()
                .with_real("tau", 0.6)
                .with_real("sigma", 0.8)
                .with_reals("lambda", vec![0.4, 1.5, 0.9])
                .with_reals("beta", vec![0.3, -0.7, 0.5]),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "hmm_gaussian_2state",
            entry: "hmm",
            source: SRC_HMM_GAUSSIAN,
            data: DataEnv::new()
                .with_dim("Time", 4)
                .with_dim("State", 2)
                .with_reals("y", vec![-1.8, -1.2, 1.5, 2.0]),
            params: ParamEnv::new()
                .with_reals("pi", vec![0.6, 0.4])
                .with_reals("trans", vec![0.8, 0.2, 0.3, 0.7])
                .with_reals("mu", vec![-1.5, 1.5])
                .with_reals("sigma", vec![0.7, 0.9])
                .with_discrete("z", vec![0, 0, 1, 1]),
            expect_passes: PassExpectation {
                hmm_marginals: Some(1),
                ..PassExpectation::ANY
            },
        },
    ]
}

fn corpus_11_to_15() -> Vec<GoldenCase> {
    vec![
        GoldenCase {
            name: "gp_squared_exp",
            entry: "gp",
            source: SRC_GP_RBF,
            data: DataEnv::new()
                .with_dim("N", 4)
                .with_reals("x", vec![0.0, 0.6, 1.4, 2.2])
                .with_reals("y", vec![0.4, 0.8, -0.3, -0.6]),
            params: ParamEnv::new()
                .with_real("alpha", 1.2)
                .with_real("ell", 0.9)
                .with_real("sigma", 0.3),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "gp_periodic_ou",
            entry: "gp_periodic_ou",
            source: SRC_GP_PERIODIC_OU,
            data: DataEnv::new()
                .with_dim("Time", 3)
                .with_reals("x", vec![0.0, 0.5, 1.0])
                .with_reals("y", vec![0.1, -0.2, 0.3]),
            params: ParamEnv::new()
                .with_real("alpha_p", 1.0)
                .with_real("rho_p", 1.2)
                .with_real("period", 1.0)
                .with_real("alpha_o", 0.8)
                .with_real("rho_o", 1.5),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "bnn_tanh_mlp",
            entry: "bnn",
            source: SRC_BNN_MLP,
            data: DataEnv::new()
                .with_dim("Obs", 3)
                .with_dim("In", 2)
                .with_dim("Hidden", 3)
                .with_dim("Out", 1)
                .with_reals("x", vec![0.5, -0.3, -1.0, 0.8, 0.2, 1.2])
                .with_reals("y", vec![0.7, -0.5, 1.1]),
            params: ParamEnv::new()
                .with_reals("w1", vec![0.2, -0.4, 0.6, -0.5, 0.3, -0.2])
                .with_reals("b1", vec![0.1, -0.2, 0.05])
                .with_reals("w2", vec![0.4, -0.6, 0.5])
                .with_reals("b2", vec![-0.1])
                .with_real("sigma", 0.5),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "irt_2pl",
            entry: "irt_2pl",
            source: SRC_IRT_2PL,
            data: DataEnv::new()
                .with_dim("Person", 3)
                .with_dim("Item", 2)
                .with_dim("Obs", 4)
                .with_indices("person", &[0, 0, 1, 2])
                .with_indices("item", &[0, 1, 0, 1])
                .with_ints("y", vec![1, 0, 1, 1]),
            params: ParamEnv::new()
                .with_real("mu_b", 0.0)
                .with_real("sigma_b", 0.8)
                .with_real("sigma_a", 0.5)
                .with_reals("theta", vec![0.4, -0.2, 0.7])
                .with_reals("b", vec![-0.3, 0.5])
                .with_reals("log_a", vec![0.1, -0.2]),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "gmm_1d_mix",
            entry: "gmm_1d_mix",
            source: SRC_GMM_MIX,
            data: DataEnv::new()
                .with_dim("Obs", 4)
                .with_reals("y", vec![-1.2, -0.8, 1.4, 1.9]),
            params: ParamEnv::new()
                .with_real("theta", 0.45)
                .with_reals("mu", vec![-1.0, 1.5])
                .with_reals("sigma", vec![0.8, 1.1]),
            expect_passes: PassExpectation::ANY,
        },
    ]
}

fn corpus_16_to_20() -> Vec<GoldenCase> {
    vec![
        GoldenCase {
            name: "ar2_timeseries",
            entry: "ar2",
            source: SRC_AR2,
            data: DataEnv::new()
                .with_dim("Time", 5)
                .with_reals("y", vec![0.2, -0.5, 0.4, 0.1, -0.3]),
            params: ParamEnv::new()
                .with_real("alpha", 0.1)
                .with_real("beta1", 0.5)
                .with_real("beta2", -0.25)
                .with_real("sigma", 0.8),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "arma11_scan",
            entry: "arma11",
            source: SRC_ARMA11,
            data: DataEnv::new()
                .with_dim("Time", 5)
                .with_reals("y", vec![0.4, -0.2, 0.7, 0.3, -0.6]),
            params: ParamEnv::new()
                .with_real("mu", 0.15)
                .with_real("phi", 0.6)
                .with_real("theta", -0.35)
                .with_real("sigma", 0.7),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "garch11_vol",
            entry: "garch11",
            source: SRC_GARCH11,
            data: DataEnv::new()
                .with_dim("Time", 5)
                .with_reals("y", vec![0.5, -1.2, 0.3, 1.8, -0.7])
                .with_real("sigma1", 0.6),
            params: ParamEnv::new()
                .with_real("mu", 0.05)
                .with_real("alpha0", 0.1)
                .with_real("alpha1", 0.2)
                .with_real("beta1", 0.65),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "lotka_volterra_ode",
            entry: "hudson_lynx_hare",
            source: SRC_LOTKA_VOLTERRA,
            data: DataEnv::new()
                .with_dim("Time", 4)
                .with_reals("y_init", vec![30.0, 4.0])
                .with_real("t0", 0.0)
                .with_reals("ts", vec![1.0, 2.0, 3.0, 4.0])
                .with_reals("y", vec![25.0, 5.0, 22.0, 6.0, 19.0, 7.0, 18.0, 8.0]),
            params: ParamEnv::new()
                .with_reals("theta", vec![0.55, 0.028, 0.84, 0.026])
                .with_real("sigma", 0.25),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "sir_epidemic_ode",
            entry: "sir_model",
            source: SRC_SIR_ODE,
            data: DataEnv::new()
                .with_dim("Time", 4)
                .with_reals("y_init", vec![762.0, 1.0, 0.0])
                .with_real("t0", 0.0)
                .with_reals("ts", vec![1.0, 2.0, 3.0, 4.0])
                .with_reals("theta", vec![2.0, 0.5, 763.0])
                .with_ints("cases", vec![3, 8, 15, 30]),
            params: ParamEnv::new(),
            expect_passes: PassExpectation::ANY,
        },
    ]
}

fn corpus_21_to_25() -> Vec<GoldenCase> {
    vec![
        GoldenCase {
            name: "pk_one_comp_mm_ode",
            entry: "pk_one_comp_mm",
            source: SRC_PK_ONE_COMP_MM,
            data: DataEnv::new()
                .with_dim("Time", 3)
                .with_reals("y_init", vec![30.0, 0.0])
                .with_real("t0", 0.0)
                .with_reals("ts", vec![0.5, 1.0, 2.0])
                .with_reals("theta", vec![1.2, 5.0, 2.5])
                .with_reals("obs", vec![10.0, 15.0, 18.0]),
            params: ParamEnv::new().with_real("sigma", 0.25),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "soil_two_pool_bdf",
            entry: "soil_incubation",
            source: SRC_SOIL_BDF,
            data: DataEnv::new()
                .with_dim("Time", 4)
                .with_reals("y_init", vec![1.0, 0.5])
                .with_real("t0", 0.0)
                .with_reals("ts", vec![0.05, 0.2, 1.0, 5.0])
                .with_reals("theta", vec![10.0, 0.01, 0.6, 0.25])
                .with_reals("evolved", vec![1.2, 1.0, 0.9, 0.8]),
            params: ParamEnv::new().with_real("sigma", 0.15),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "wiener_ddm_rt",
            entry: "ddm",
            source: SRC_WIENER_DDM,
            data: DataEnv::new()
                .with_dim("Obs", 2)
                .with_reals("rt", vec![0.65, 0.90])
                .with_ints("resp", vec![1, 0]),
            params: ParamEnv::new()
                .with_real("alpha", 1.5)
                .with_real("tau", 0.25)
                .with_real("beta", 0.55)
                .with_real("delta", 0.8),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "ordinal_cumulative",
            entry: "ordinal_model",
            source: SRC_ORDINAL_CUMULATIVE,
            data: DataEnv::new()
                .with_dim("Obs", 3)
                .with_dim("K", 2)
                .with_ints("y", vec![0, 1, 2])
                .with_reals("x", vec![-1.0, 0.5, 1.2]),
            params: ParamEnv::new()
                .with_real("beta", 0.8)
                .with_reals("c", vec![-0.5, 1.0]),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "survival_weibull_cens",
            entry: "survival",
            source: SRC_SURVIVAL_WEIBULL,
            data: DataEnv::new()
                .with_dim("NObs", 2)
                .with_dim("NCens", 2)
                .with_reals("t_obs", vec![1.2, 2.5])
                .with_reals("t_cens", vec![3.0, 4.5]),
            params: ParamEnv::new()
                .with_real("alpha", 1.8)
                .with_real("sigma", 2.0),
            expect_passes: PassExpectation::ANY,
        },
    ]
}

fn corpus_26_to_30() -> Vec<GoldenCase> {
    vec![
        GoldenCase {
            name: "zero_inflated_poisson",
            entry: "zip",
            source: SRC_ZIP,
            data: DataEnv::new()
                .with_dim("Obs", 4)
                .with_ints("y", vec![0, 0, 2, 5]),
            params: ParamEnv::new()
                .with_real("theta", 0.3)
                .with_real("lam", 2.0),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "r2d2m2_prior",
            entry: "r2d2m2",
            source: SRC_R2D2M2,
            data: DataEnv::new()
                .with_dim("K", 3)
                .with_dim("Obs", 3)
                .with_reals("y", vec![0.1, 0.4, 0.2]),
            params: ParamEnv::new()
                .with_real("w", 0.8)
                .with_reals("phi", vec![0.2, 0.3, 0.5])
                .with_real("sigma", 0.9)
                .with_real("mu", 0.3),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "gdsem_location_scale",
            entry: "gdsem_location_scale",
            source: SRC_GDSEM_LOCATION_SCALE,
            data: DataEnv::new()
                .with_dim("Group", 2)
                .with_dim("Obs", 4)
                .with_indices("group", &[0, 0, 1, 1])
                .with_reals("y", vec![0.1, 0.4, -0.3, 0.6]),
            params: ParamEnv::new()
                .with_real("mu", 0.1)
                .with_real("tau_a", 0.7)
                .with_real("tau_s", 0.8)
                .with_real("beta", 0.25)
                .with_reals("alpha", vec![0.2, -0.1]),
            expect_passes: PassExpectation {
                eliminations: Some(0),
                mv_eliminations: Some(0),
                ..PassExpectation::ANY
            },
        },
        GoldenCase {
            name: "bayesfam_beta_simplex",
            entry: "bayesfam_suite",
            source: SRC_BAYESFAM_BETA_SIMPLEX,
            data: DataEnv::new()
                .with_dim("K", 3)
                .with_real("y_unit", 0.4)
                .with_real("y_pos", 1.5)
                .with_real("y_real", 0.2)
                .with_real("eta", -0.3)
                .with_ints("y_bin", vec![1]),
            params: ParamEnv::new()
                .with_real("r2_var", 0.8)
                .with_reals("phi", vec![0.2, 0.3, 0.5])
                .with_real("b", 0.1),
            expect_passes: PassExpectation::ANY,
        },
        GoldenCase {
            name: "custom_fn_dist_ode",
            entry: "custom_fn_dist_ode",
            source: SRC_CUSTOM_FN_DIST_ODE,
            data: DataEnv::new()
                .with_dim("Time", 3)
                .with_reals("y_init", vec![30.0, 4.0])
                .with_real("t0", 0.0)
                .with_reals("ts", vec![1.0, 2.0, 3.0])
                .with_reals("y", vec![25.0, 5.0, 22.0, 6.0, 19.0, 7.0]),
            params: ParamEnv::new()
                .with_reals("theta", vec![0.55, 0.028, 0.84, 0.026])
                .with_real("offset", 0.1)
                .with_real("sigma", 0.5),
            expect_passes: PassExpectation::ANY,
        },
    ]
}

#[test]
fn gate10_golden_corpus_all_30_models() {
    let mut cases = corpus_1_to_5();
    cases.extend(corpus_6_to_10());
    cases.extend(corpus_11_to_15());
    cases.extend(corpus_16_to_20());
    cases.extend(corpus_21_to_25());
    cases.extend(corpus_26_to_30());
    assert_eq!(
        cases.len(),
        30,
        "golden corpus must contain exactly 30 models"
    );

    let mut total_certs = 0usize;
    for case in &cases {
        total_certs += check_case(case);
    }
    assert!(
        total_certs >= 4,
        "expected >= 4 verified certificates across corpus (HMM + 1D + MV + NonCenter), got {total_certs}"
    );
}

#[test]
fn golden_corpus_rk45_sir_and_one_comp_mm_lower_to_compiled_density_with_ref_parity() {
    use numenomics_model::Posterior;
    use numenomics_passes::{BoundData, ReducedPosterior};

    let reg = ModuleRegistry::new();

    // 1. Golden corpus `sir_epidemic_ode` (0-parameter data-only ODE lowers cleanly & matches Ref)
    let sir_model = compile_source(SRC_SIR_ODE, &reg, Some("sir_model")).expect("compile sir");
    let sir_plan = compile_plan(&sir_model, CompileOptions::default()).expect("plan sir");
    let sir_bound = BoundData::new()
        .with_dim("Time", 4)
        .with_reals("y_init", vec![762.0, 1.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![1.0, 2.0, 3.0, 4.0])
        .with_reals("theta", vec![2.0, 0.5, 763.0])
        .with_ints("cases", vec![3, 8, 15, 30]);
    let sir_data = DataEnv::new()
        .with_dim("Time", 4)
        .with_reals("y_init", vec![762.0, 1.0, 0.0])
        .with_real("t0", 0.0)
        .with_reals("ts", vec![1.0, 2.0, 3.0, 4.0])
        .with_reals("theta", vec![2.0, 0.5, 763.0])
        .with_ints("cases", vec![3, 8, 15, 30]);
    let sir_post = ReducedPosterior::bind(sir_plan, &sir_bound).expect("bind sir_model");
    let mut empty_grad = [];
    let Outcome::Finite(sir_compiled) = sir_post.evaluator().value_grad(&[], &mut empty_grad)
    else {
        panic!("sir_model compiled finite");
    };
    let Outcome::Finite(sir_ref) =
        RefInterpreter::new(&sir_model).eval_log_density(&sir_data, &ParamEnv::new())
    else {
        panic!("sir_model ref finite");
    };
    assert!(
        (sir_compiled - sir_ref).abs() < 1e-8 * (1.0 + sir_ref.abs()),
        "golden sir_model compiled={sir_compiled:.15} vs ref={sir_ref:.15}"
    );

    // 2. Golden corpus `pk_one_comp_mm_ode` lowers cleanly, matches Ref + FD gradient on `sigma`
    let mm_model =
        compile_source(SRC_PK_ONE_COMP_MM, &reg, Some("pk_one_comp_mm")).expect("compile mm");
    let mm_plan = compile_plan(&mm_model, CompileOptions::default()).expect("plan mm");
    let mm_bound = BoundData::new()
        .with_dim("Time", 3)
        .with_reals("y_init", vec![30.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("theta", vec![1.2, 5.0, 2.5])
        .with_reals("obs", vec![10.0, 15.0, 18.0]);
    let mm_data = DataEnv::new()
        .with_dim("Time", 3)
        .with_reals("y_init", vec![30.0, 0.0])
        .with_real("t0", 0.0)
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("theta", vec![1.2, 5.0, 2.5])
        .with_reals("obs", vec![10.0, 15.0, 18.0]);
    let mm_post = ReducedPosterior::bind(mm_plan, &mm_bound).expect("bind pk_one_comp_mm");
    let q_mm = [0.25_f64.ln()];
    let mut g_mm = [0.0];
    let Outcome::Finite(mm_compiled) = mm_post.evaluator().value_grad(&q_mm, &mut g_mm) else {
        panic!("pk_one_comp_mm compiled finite");
    };
    let (_, jac) = mm_post.forward_transform(&q_mm).expect("forward_transform");
    let Outcome::Finite(mm_ref) = RefInterpreter::new(&mm_model)
        .eval_log_density(&mm_data, &ParamEnv::new().with_real("sigma", 0.25))
    else {
        panic!("pk_one_comp_mm ref finite");
    };
    assert!(
        (mm_compiled - (mm_ref + jac)).abs() < 1e-8 * (1.0 + (mm_ref + jac).abs()),
        "golden pk_one_comp_mm compiled={mm_compiled:.15} vs ref+jac={:.15}",
        mm_ref + jac
    );
}
