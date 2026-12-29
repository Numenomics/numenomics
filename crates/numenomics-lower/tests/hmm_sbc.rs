//! HMM SBC and large-scale compile/eval budget tests:
//! 1. Pass 3 exact HMM marginalization live SBC calibration with verified rewrite
//!    certificates on a label-identified 2-state HMM (`mu: ordered[State] ~ normal(0, 2)`
//!    eliminating label switching via the Pass 6 `OrderedExp` bijector).
//! 2. Compile and gradient-evaluation speed budget benchmark for `demo.schools` at
//!    `G = 1,000, N = 5,000` (`1,003 -> 3` via Pass 4 `LogQuad`).

use numenomics_cert::verify_certificate;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_lower::{
    JOINT_LOG_LIK_NAME, PointwiseLogLik, SampleConfig, evaluate_sbc_ranks, sample_posterior,
};
use numenomics_model::{Draw, Posterior};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::{Duration, Instant};

const HMM_ORDERED_NUM: &str = r"
module demo.hmm_ordered

model hmm_ordered[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    mu: ordered[State] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t > 0, trans[z[t - 1]], pi))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";

const SCHOOLS_NUM: &str = r"
module demo.schools

model schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
    emit school_mean = alpha
}
";

const SEED_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_open01(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) + 1;
        #[allow(clippy::cast_precision_loss)]
        let u = bits as f64 / ((1_u64 << 53) as f64 + 1.0);
        u
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

struct HmmPriorDraw {
    pi: [f64; 2],
    trans: [f64; 4],
    mu: [f64; 2],
    sigma: f64,
    z: Vec<usize>,
    y: Vec<f64>,
}

/// Exact forward simulator for `hmm_ordered` with `State = 2`.
///
/// Used in place of `numenomics_lower::run_sbc` because `PriorPredictive::sample`
/// (`effects.rs`) eagerly evaluates both branches of `MapOp::Select` on `t == 0`
/// (failing on `z[t - 1]` while `z` is unbound), does not enforce order statistics
/// for `ordered[State]`, and `sbc.rs` does not yet replay `plan.hmm_marginals`.
fn simulate_hmm_ordered(time_len: usize, seed: u64) -> HmmPriorDraw {
    let mut rng = Substream::new(seed, PhaseDomain::Production, 0, 0);

    // Dirichlet([1, 1]) is exact Uniform(0, 1) on the 2-simplex.
    let p0 = rng.uniform_f64_half_open().clamp(1e-9, 1.0 - 1e-9);
    let t00 = rng.uniform_f64_half_open().clamp(1e-9, 1.0 - 1e-9);
    let t10 = rng.uniform_f64_half_open().clamp(1e-9, 1.0 - 1e-9);
    let pi = [p0, 1.0 - p0];
    let trans = [t00, 1.0 - t00, t10, 1.0 - t10];

    // Sorted i.i.d. Normal(0, 2) draws are exact for `mu: ordered[2] ~ normal(0, 2)`.
    let a = 2.0 * rng.normal_f64();
    let b = 2.0 * rng.normal_f64();
    let mu = if a <= b { [a, b] } else { [b, a] };

    let u_sig = (1.0 - rng.uniform_f64_half_open()).max(1e-15);
    let sigma = -u_sig.ln();

    let mut z = Vec::with_capacity(time_len);
    let mut y = Vec::with_capacity(time_len);
    for step in 0..time_len {
        let prob_zero = if step == 0 {
            pi[0]
        } else {
            trans[z[step - 1] * 2]
        };
        let state = usize::from(rng.uniform_f64_half_open() >= prob_zero);
        z.push(state);
        y.push(mu[state] + sigma * rng.normal_f64());
    }

    HmmPriorDraw {
        pi,
        trans,
        mu,
        sigma,
        z,
        y,
    }
}

fn randomized_rank(draws: &[f64], true_val: f64, rng: &mut Substream) -> usize {
    let mut less = 0usize;
    let mut ties = 0usize;
    for &d in draws {
        match d.total_cmp(&true_val) {
            Ordering::Less => less += 1,
            Ordering::Equal => ties += 1,
            Ordering::Greater => {}
        }
    }
    if ties == 0 {
        less
    } else {
        #[allow(clippy::cast_precision_loss)]
        let span = (ties + 1) as f64;
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let offset = (rng.uniform_f64_half_open() * span).floor() as usize;
        less + offset.min(ties)
    }
}

fn draw_to_hmm_param_env(draw: &Draw) -> ParamEnv {
    let mut reals = draw.values.clone();
    let mut discrete = BTreeMap::new();
    if let Some(z_vals) = reals.remove("z") {
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let z_idx: Vec<usize> = z_vals.into_iter().map(|v| v.round() as usize).collect();
        discrete.insert("z".to_owned(), z_idx);
    }
    ParamEnv { reals, discrete }
}

fn extract_coord(draws: &[Draw], var_name: &str, idx: usize) -> Vec<f64> {
    draws.iter().map(|d| d.values[var_name][idx]).collect()
}

#[test]
#[allow(clippy::too_many_lines)]
fn gate8_sbc_pass3_hmm_marginal_calibrated() {
    const TIME_LEN: usize = 12;
    const N_STATES: usize = 2;
    const N_SIMS: usize = 16;
    const N_CHAINS: usize = 2;
    const N_WARMUP: usize = 80;
    const N_DRAWS: usize = 80;
    const MAX_RANK: usize = N_CHAINS * N_DRAWS;
    const LOG_GAMMA_THRESHOLD: f64 = -6.0;
    const BASE_SEED: u64 = 0x2026_1227_0008;

    let model = compile_source(HMM_ORDERED_NUM, &ModuleRegistry::new(), Some("hmm_ordered"))
        .expect("compile hmm_ordered");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    assert_eq!(
        plan.hmm_marginals.len(),
        1,
        "Pass 3 must marginalize discrete state sequence `z`"
    );
    let hmm_elim = &plan.hmm_marginals[0];
    verify_certificate(
        &plan.pre_density,
        &plan.post_constrained,
        &hmm_elim.certificate,
    )
    .expect("Pass 3 HMM rewrite certificate must verify");

    let mut ranks: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let tracked_names = [
        "pi[0]",
        "trans[0]",
        "trans[2]",
        "mu[0]",
        "mu[1]",
        "sigma",
        JOINT_LOG_LIK_NAME,
    ];
    for name in tracked_names {
        ranks.insert(name, Vec::with_capacity(N_SIMS));
    }

    let mut total_divergences = 0usize;

    for sim_idx in 0..N_SIMS {
        let sim_seed =
            BASE_SEED.wrapping_add(u64::try_from(sim_idx).unwrap_or(0).wrapping_mul(SEED_MIX));
        let truth = simulate_hmm_ordered(TIME_LEN, sim_seed);

        let bound = BoundData::new()
            .with_dim("Time", TIME_LEN)
            .with_dim("State", N_STATES)
            .with_reals("y", truth.y.clone());
        let posterior = ReducedPosterior::bind(plan.clone(), &bound).expect("bind HMM posterior");
        // pi (1) + trans (2) + mu (2) + sigma (1) = 6 unconstrained coordinates
        assert_eq!(posterior.layout().total_dim, 6);

        let sample_cfg = SampleConfig {
            n_chains: N_CHAINS,
            n_warmup: N_WARMUP,
            n_draws: N_DRAWS,
            seed: sim_seed ^ 0x517C_C1B7_2722_0A95,
        };
        let out = sample_posterior(&posterior, &sample_cfg, "hmm_ordered")
            .expect("sample marginalized HMM");
        assert_eq!(out.reconstructed_draws.len(), MAX_RANK);
        total_divergences += out.divergences;

        // Confirm FFBS discrete state reconstruction and OrderedExp ordering invariant.
        for draw in &out.reconstructed_draws {
            let z = draw.values.get("z").expect("FFBS-reconstructed z");
            assert_eq!(z.len(), TIME_LEN);
            assert!(
                z.iter()
                    .all(|&s| (s - 0.0).abs() < 1e-12 || (s - 1.0).abs() < 1e-12),
                "invalid HMM state in draw: {z:?}"
            );
            let mu = draw.values.get("mu").expect("reconstructed mu");
            assert!(mu[0] < mu[1], "OrderedExp invariant violated: mu={mu:?}");
        }

        let ref_data = DataEnv::new()
            .with_dim("Time", TIME_LEN)
            .with_dim("State", N_STATES)
            .with_reals("y", truth.y);
        let true_params = ParamEnv::new()
            .with_reals("pi", truth.pi.to_vec())
            .with_reals("trans", truth.trans.to_vec())
            .with_reals("mu", truth.mu.to_vec())
            .with_real("sigma", truth.sigma)
            .with_discrete("z", truth.z);
        let true_ll = PointwiseLogLik
            .eval(&model, &ref_data, &true_params)
            .expect("true HMM log_lik")
            .total;
        let ll_draws: Vec<f64> = out
            .reconstructed_draws
            .iter()
            .map(|draw| {
                let d_params = draw_to_hmm_param_env(draw);
                PointwiseLogLik
                    .eval(&model, &ref_data, &d_params)
                    .expect("draw HMM log_lik")
                    .total
            })
            .collect();

        let mut tie_rng = Substream::new(
            sim_seed ^ 0xA24B_AED4_963E_E407,
            PhaseDomain::Production,
            0,
            0,
        );
        ranks
            .get_mut("pi[0]")
            .expect("pi[0] bucket")
            .push(randomized_rank(
                &extract_coord(&out.reconstructed_draws, "pi", 0),
                truth.pi[0],
                &mut tie_rng,
            ));
        ranks
            .get_mut("trans[0]")
            .expect("trans[0] bucket")
            .push(randomized_rank(
                &extract_coord(&out.reconstructed_draws, "trans", 0),
                truth.trans[0],
                &mut tie_rng,
            ));
        ranks
            .get_mut("trans[2]")
            .expect("trans[2] bucket")
            .push(randomized_rank(
                &extract_coord(&out.reconstructed_draws, "trans", 2),
                truth.trans[2],
                &mut tie_rng,
            ));
        ranks
            .get_mut("mu[0]")
            .expect("mu[0] bucket")
            .push(randomized_rank(
                &extract_coord(&out.reconstructed_draws, "mu", 0),
                truth.mu[0],
                &mut tie_rng,
            ));
        ranks
            .get_mut("mu[1]")
            .expect("mu[1] bucket")
            .push(randomized_rank(
                &extract_coord(&out.reconstructed_draws, "mu", 1),
                truth.mu[1],
                &mut tie_rng,
            ));
        ranks
            .get_mut("sigma")
            .expect("sigma bucket")
            .push(randomized_rank(
                &extract_coord(&out.reconstructed_draws, "sigma", 0),
                truth.sigma,
                &mut tie_rng,
            ));
        ranks
            .get_mut(JOINT_LOG_LIK_NAME)
            .expect("joint_log_lik bucket")
            .push(randomized_rank(&ll_draws, true_ll, &mut tie_rng));
    }

    eprintln!(
        "Gate 8 Pass 3 HMM SBC ({N_SIMS} sims, T={TIME_LEN}, total_divergences={total_divergences}):"
    );
    for name in tracked_names {
        let q = evaluate_sbc_ranks(name, &ranks[name], MAX_RANK, LOG_GAMMA_THRESHOLD);
        eprintln!(
            "  {:<16} log_gamma={:>8.3} cov50={:.3} cov90={:.3} passed={}",
            q.name, q.log_gamma, q.coverage_50, q.coverage_90, q.passed
        );
        assert!(
            q.passed,
            "Pass 3 HMM SBC calibration failed for `{name}`: log_gamma={} < {LOG_GAMMA_THRESHOLD} (ranks={:?})",
            q.log_gamma, q.ranks
        );
    }
}

#[test]
fn gate8_compile_and_eval_speed_budget_1000_schools() {
    const N_SCHOOLS: usize = 1_000;
    const N_OBS: usize = 5_000;
    const N_GRAD_EVALS: usize = 1_000;
    const COMPILE_BUDGET: Duration = Duration::from_millis(50);
    const EVAL_BUDGET: Duration = Duration::from_millis(200);

    let model = compile_source(SCHOOLS_NUM, &ModuleRegistry::new(), Some("schools"))
        .expect("compile schools");

    // 1. Cold compile_plan + verify_certificate budget (< 50 ms).
    let t_compile = Instant::now();
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    assert_eq!(plan.eliminations.len(), 1, "Pass 4 must collapse `alpha`");
    let elim = &plan.eliminations[0];
    verify_certificate(&plan.pre_density, &elim.rewrite.post, &elim.certificate)
        .expect("Pass 4 rewrite certificate must verify");
    let compile_elapsed = t_compile.elapsed();

    assert!(
        compile_elapsed < COMPILE_BUDGET,
        "cold compile_plan + verify_certificate took {compile_elapsed:?} (budget {COMPILE_BUDGET:?})"
    );

    let mut rng = SplitMix64::new(0x2026_1227_1000);
    let true_mu = 1.2;
    let true_tau = 0.7;
    let true_sigma = 1.1;
    let alpha_true: Vec<f64> = (0..N_SCHOOLS)
        .map(|_| true_mu + true_tau * rng.next_normal())
        .collect();
    let school_idx: Vec<usize> = (0..N_OBS).map(|i| i % N_SCHOOLS).collect();
    let y: Vec<f64> = school_idx
        .iter()
        .map(|&g| alpha_true[g] + true_sigma * rng.next_normal())
        .collect();

    let data = BoundData::new()
        .with_dim("School", N_SCHOOLS)
        .with_dim("Obs", N_OBS)
        .with_indices("school", &school_idx)
        .with_reals("y", y);

    // 2. ReducedPosterior::bind + 1,000 gradient evaluations budget (< 200 ms).
    let t_eval = Instant::now();
    let posterior = ReducedPosterior::bind(plan, &data).expect("bind reduced posterior");
    assert_eq!(posterior.layout().total_dim, 3);
    let mut evaluator = posterior.evaluator();
    let mut grad = vec![0.0_f64; 3];
    let mut checksum = 0.0_f64;
    for step in 0..N_GRAD_EVALS {
        #[allow(clippy::cast_precision_loss)]
        let s = (step as f64) * 0.001;
        let q = [0.2 + s, -0.3 + 0.5 * s, 0.1 - 0.25 * s];
        let lp = evaluator
            .value_grad(&q, &mut grad)
            .as_finite()
            .expect("finite reduced logp");
        assert!(grad.iter().all(|g| g.is_finite()));
        checksum += lp + grad[0];
    }
    let eval_elapsed = t_eval.elapsed();
    assert!(checksum.is_finite());
    assert!(
        eval_elapsed < EVAL_BUDGET,
        "bind + {N_GRAD_EVALS} grad evals took {eval_elapsed:?} (budget {EVAL_BUDGET:?})"
    );

    // 3. Full multi-chain Cascade NUTS with zero divergences and all 1,003 coords reconstructed.
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 100,
        n_draws: 100,
        seed: 17,
    };
    let t_sample = Instant::now();
    let out = sample_posterior(&posterior, &cfg, "schools").expect("sample 1000 schools");
    let sample_elapsed = t_sample.elapsed();

    eprintln!(
        "Gate 8 1000-school benchmark: compile+cert={compile_elapsed:?}, bind+{N_GRAD_EVALS}grad={eval_elapsed:?}, nuts={sample_elapsed:?}, dims={}->{}, div={}",
        out.full_dim, out.reduced_dim, out.divergences
    );

    assert_eq!(out.reduced_dim, 3);
    assert_eq!(out.full_dim, N_SCHOOLS + 3);
    assert_eq!(out.total_draws, 200);
    assert_eq!(out.divergences, 0, "expected zero divergences");
    assert_eq!(out.reconstructed_draws.len(), 200);

    for draw in &out.reconstructed_draws {
        let alpha = draw.values.get("alpha").expect("reconstructed alpha");
        assert_eq!(alpha.len(), N_SCHOOLS);
        assert!(alpha.iter().all(|v| v.is_finite()));
        assert!(draw.values["mu"][0].is_finite());
        assert!(draw.values["tau"][0].is_finite() && draw.values["tau"][0] > 0.0);
        assert!(draw.values["sigma"][0].is_finite() && draw.values["sigma"][0] > 0.0);
    }
}

/// Issue #210 regression: when the upper component `mu[1]` of an `ordered[State]` vector is
/// pinned tightly by data while `mu[0]` is free (as happens in HMM simulations where all or
/// most steps occupy state 1), `OrderedExp` created an exponentially stiff curved ridge
/// (`1 + exp(2 u_1)`) causing thousands of divergences and severe `mu[0]` miscalibration.
/// Centered `OrderedSoftplus` + `LowRankFisher`/WALNUTS keeps divergences at zero and passes SBC.
#[test]
fn issue_210_ordered_upper_pinned_prior_sbc_calibrated() {
    use numenomics_lower::{SbcConfig, run_sbc};

    let src = r"
model ordered_pin1[State, Obs](state_idx: index[State][Obs], y: real[Obs]) {
    mu: ordered[State] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu[state_idx[i]], sigma)
    }
}
";
    let model = compile_source(src, &ModuleRegistry::new(), Some("ordered_pin1"))
        .expect("compile ordered_pin1");
    let bound = BoundData::new()
        .with_dim("State", 2)
        .with_dim("Obs", 12)
        .with_indices("state_idx", &[1; 12]);
    let cfg = SbcConfig {
        n_sims: 64,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 160,
            n_draws: 80,
            seed: 42,
        },
        optimize_level: 6,
        primed_bounds: BTreeMap::new(),
        include_joint_log_lik: true,
        max_tracked_params: 8,
        // Each of the 4 tracked quantities of a calibrated model scores below -6.0 with ~5%
        // probability (~19% family-wise), matching `sbc_certified_passes.rs` / `posterior_sbc.rs`.
        log_gamma_threshold: -7.5,
    };
    let report = run_sbc(&model, &bound, &cfg).expect("run ordered_pin1 Prior SBC");
    assert_eq!(report.n_failed_sims, 0, "{}", report.to_text());
    assert!(
        report.passed,
        "ordered_pin1 Prior SBC must pass:\n{}",
        report.to_text()
    );
    let mu0 = report
        .quantities
        .iter()
        .find(|q| q.name == "mu[0]")
        .expect("mu[0] tracked");
    assert!(
        mu0.passed,
        "mu[0] must be calibrated under centered OrderedSoftplus:\n{}",
        report.to_text()
    );
}
