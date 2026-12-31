//! End-to-end Pass 4 v0.10.0 Wave 1A (`pudding@7693f8fb`: `V010StructuralPasses.lean` Section 1
//! and Markov `potential += normal_lpdf` Lift) audit, 5-seed posterior moment & quantile parity,
//! and `--release` 5-seed ESS/s ablation benchmark.

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use numenomics_cert::{
    RULE_CONJUGATE_BETA_BINOMIAL, RULE_CONJUGATE_DIRICHLET_MULTINOMIAL,
    RULE_CONJUGATE_GAMMA_POISSON, RULE_DYNAMIC_BLOCK_MARGINAL, THEOREM_CONJUGATE_BETA_BINOMIAL,
    THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL, THEOREM_CONJUGATE_GAMMA_POISSON,
};
use numenomics_lower::{SampleConfig, audit_plan, sample_posterior};
use numenomics_model::{Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, compile_black_box, compile_plan,
};
use numenomics_syntax::{ModuleRegistry, compile_source};

const EFRON_MORRIS_NUM: &str = r"
model v09_efron_morris_baseball[N](
    at_bats: int[N],
    hits: int[N]
) {
    m: unit ~ uniform(0.0, 1.0)
    kappa: lower(1.0) ~ flat()
    potential(kappa) += log(1.5) - 2.5 * log(kappa)

    plate i in N {
        phi[i]: unit ~ beta(m * kappa, (1.0 - m) * kappa)
        observe hits[i] ~ binomial(at_bats[i], phi[i])
    }
}
";

const EFRON_MORRIS_AT_BATS: [i64; 18] = [45; 18];
const EFRON_MORRIS_HITS: [i64; 18] = [
    18, 17, 16, 15, 14, 14, 13, 12, 11, 11, 10, 10, 10, 10, 10, 9, 8, 7,
];

const BROWNIAN_MOTION_MISSING_NUM: &str = r"
model v09_brownian_motion_missing[seq T = 30, N_obs](
    obs_indices: index[T][N_obs],
    obs_values: real[N_obs]
) {
    innovation_noise_scale: positive ~ log_normal(0.0, 2.0)
    observation_noise_scale: positive ~ log_normal(0.0, 2.0)
    locs: real[T] ~ flat()

    plate t in T {
        potential(locs, innovation_noise_scale) += select(
            t == 0,
            normal_lpdf(locs[0], 0.0, innovation_noise_scale),
            normal_lpdf(locs[t], locs[t - 1], innovation_noise_scale)
        )
    }
    plate n in N_obs {
        observe obs_values[n] ~ normal(locs[obs_indices[n]], observation_noise_scale)
    }
}
";

const GAMMA_POISSON_EXPOSURE_NUM: &str = r"
model gamma_poisson_exposure[K](e: real[K], y: int[K]) {
    alpha: positive ~ gamma(3.0, 1.0)
    beta: positive ~ gamma(2.0, 1.0)
    lam: positive ~ gamma(alpha, beta)
    plate i in K {
        observe y[i] ~ poisson(e[i] * lam)
    }
}
";

const DIRICHLET_MULTINOMIAL_NUM: &str = r"
model dirichlet_multinomial_hier[G, K = 4](y: int[G, K]) {
    plate k in K {
        alpha[k]: positive ~ gamma(3.0, 1.0)
    }
    plate g in G {
        p[g]: simplex[K] ~ dirichlet(alpha)
        observe y[g] ~ multinomial(p[g])
    }
}
";

fn efron_morris_data() -> BoundData {
    BoundData::new()
        .with_dim("N", 18)
        .with_ints("at_bats", EFRON_MORRIS_AT_BATS.to_vec())
        .with_ints("hits", EFRON_MORRIS_HITS.to_vec())
}

fn brownian_missing_data() -> BoundData {
    // Deterministic missing-middle Brownian motion (`T=30`, missing `10..20`, `N_obs=20`).
    let obs_indices: Vec<usize> = (0..30).filter(|&t| !(10..20).contains(&t)).collect();
    let obs_values: Vec<f64> = obs_indices
        .iter()
        .map(|&t| 0.3 * ((t as f64) * 0.25).sin() + 0.04 * (t as f64))
        .collect();
    BoundData::new()
        .with_dim("T", 30)
        .with_dim("N_obs", obs_indices.len())
        .with_indices("obs_indices", &obs_indices)
        .with_reals("obs_values", obs_values)
}

fn gamma_poisson_data() -> BoundData {
    BoundData::new()
        .with_dim("K", 6)
        .with_reals("e", vec![0.4, 1.0, 1.5, 2.0, 0.5, 2.5])
        .with_ints("y", vec![0, 3, 4, 6, 1, 7])
}

fn dirichlet_multinomial_data() -> BoundData {
    BoundData::new()
        .with_dim("G", 3)
        .with_dim("K", 4)
        .with_ints("y", vec![4, 6, 2, 3, 1, 5, 7, 2, 3, 3, 4, 5])
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    assert!(n > 0);
    let idx = (p * ((n - 1) as f64)).round() as usize;
    sorted[idx.min(n - 1)]
}

fn summarize_var(draws: &[f64]) -> (f64, f64, f64, f64, f64) {
    let n = draws.len() as f64;
    let mean = draws.iter().sum::<f64>() / n;
    let var = draws.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let sd = var.sqrt();
    let mut sorted = draws.to_vec();
    sorted.sort_by(f64::total_cmp);
    (
        mean,
        sd,
        quantile(&sorted, 0.10),
        quantile(&sorted, 0.50),
        quantile(&sorted, 0.90),
    )
}

/// Runs 5-seed MCMC on collapsed vs uncollapsed posteriors and asserts posterior mean, sd,
/// and (q10, q50, q90) quantiles agree within Monte Carlo tolerance for every checked parameter.
fn assert_five_seed_posterior_parity(
    model_src: &str,
    model_name: Option<&str>,
    data: &BoundData,
    expected_uncollapsed_dim: usize,
    expected_collapsed_dim: usize,
    check_vars: &[(&str, usize)],
    z_tol: f64,
    label: &str,
) {
    let reg = ModuleRegistry::new();
    let model = compile_source(model_src, &reg, model_name).expect(label);
    let plan_c = compile_plan(&model, CompileOptions::default()).expect(label);
    let plan_u = compile_black_box(&model).expect(label);

    let post_c = ReducedPosterior::bind(plan_c, data).expect("bind collapsed");
    let post_u = ReducedPosterior::bind(plan_u, data).expect("bind uncollapsed");
    assert_eq!(post_u.layout().total_dim, expected_uncollapsed_dim);
    assert_eq!(post_c.layout().total_dim, expected_collapsed_dim);

    let seeds = [101_u64, 202, 303, 404, 505];
    let mut pooled_c: Vec<Vec<f64>> = vec![Vec::new(); check_vars.len()];
    let mut pooled_u: Vec<Vec<f64>> = vec![Vec::new(); check_vars.len()];

    for &seed in &seeds {
        let cfg = SampleConfig {
            n_chains: 2,
            n_warmup: 400,
            n_draws: 400,
            seed,
        };
        let out_c = sample_posterior(&post_c, &cfg, &format!("{label}_collapsed"))
            .expect("sample collapsed");
        let out_u = sample_posterior(&post_u, &cfg, &format!("{label}_uncollapsed"))
            .expect("sample uncollapsed");
        for (slot, &(vname, vidx)) in check_vars.iter().enumerate() {
            for d in &out_c.reconstructed_draws {
                pooled_c[slot].push(d.values[vname][vidx]);
            }
            for d in &out_u.reconstructed_draws {
                pooled_u[slot].push(d.values[vname][vidx]);
            }
        }
    }

    for (slot, &(vname, vidx)) in check_vars.iter().enumerate() {
        let (mc, sc, q10c, q50c, q90c) = summarize_var(&pooled_c[slot]);
        let (mu, su, q10u, q50u, q90u) = summarize_var(&pooled_u[slot]);
        let scale = sc.max(su).max(1e-6);
        let mean_z = (mc - mu).abs() / scale;
        let sd_rel = (sc - su).abs() / scale;
        let q10_z = (q10c - q10u).abs() / scale;
        let q50_z = (q50c - q50u).abs() / scale;
        let q90_z = (q90c - q90u).abs() / scale;
        assert!(
            mean_z < z_tol && sd_rel < z_tol && q10_z < z_tol && q50_z < z_tol && q90_z < z_tol,
            "{label} `{vname}[{vidx}]` 5-seed parity failed (tol={z_tol}): \
             collapsed=(mean={mc:.4}, sd={sc:.4}, q10={q10c:.4}, q50={q50c:.4}, q90={q90c:.4}) vs \
             uncollapsed=(mean={mu:.4}, sd={su:.4}, q10={q10u:.4}, q50={q50u:.4}, q90={q90u:.4})"
        );
    }
}

#[test]
fn wave1a_all_four_targets_pass_exact_bayes_identity_audit_plan() {
    let reg = ModuleRegistry::new();

    // 1. Beta-Binomial: v09_efron_morris_baseball (20D -> 2D)
    let m_bb = compile_source(EFRON_MORRIS_NUM, &reg, Some("v09_efron_morris_baseball")).unwrap();
    let p_bb = compile_plan(&m_bb, CompileOptions::default()).unwrap();
    assert_eq!(p_bb.conjugate_eliminations.len(), 1);
    assert_eq!(
        p_bb.conjugate_eliminations[0].certificate.rule_id,
        RULE_CONJUGATE_BETA_BINOMIAL
    );
    assert_eq!(
        p_bb.conjugate_eliminations[0].certificate.theorem,
        THEOREM_CONJUGATE_BETA_BINOMIAL
    );
    let rep_bb = audit_plan(&p_bb, &efron_morris_data()).unwrap();
    assert!(
        rep_bb.passed,
        "v09_efron_morris_baseball audit_plan failed: {rep_bb:#?}"
    );

    // 2. Gamma-Poisson with exposure (`e_i >= 0`, including `e_0 = 0, y_0 = 0`)
    let m_gp = compile_source(GAMMA_POISSON_EXPOSURE_NUM, &reg, None).unwrap();
    let p_gp = compile_plan(&m_gp, CompileOptions::default()).unwrap();
    assert_eq!(p_gp.conjugate_eliminations.len(), 1);
    assert_eq!(
        p_gp.conjugate_eliminations[0].certificate.rule_id,
        RULE_CONJUGATE_GAMMA_POISSON
    );
    assert_eq!(
        p_gp.conjugate_eliminations[0].certificate.theorem,
        THEOREM_CONJUGATE_GAMMA_POISSON
    );
    let rep_gp = audit_plan(&p_gp, &gamma_poisson_data()).unwrap();
    assert!(
        rep_gp.passed,
        "gamma_poisson_exposure audit_plan failed: {rep_gp:#?}"
    );

    // 3. Dirichlet-Multinomial (K=4, G=3: 13D -> 4D)
    let m_dm = compile_source(DIRICHLET_MULTINOMIAL_NUM, &reg, None).unwrap();
    let p_dm = compile_plan(&m_dm, CompileOptions::default()).unwrap();
    assert_eq!(p_dm.conjugate_eliminations.len(), 1);
    assert_eq!(
        p_dm.conjugate_eliminations[0].certificate.rule_id,
        RULE_CONJUGATE_DIRICHLET_MULTINOMIAL
    );
    assert_eq!(
        p_dm.conjugate_eliminations[0].certificate.theorem,
        THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL
    );
    let rep_dm = audit_plan(&p_dm, &dirichlet_multinomial_data()).unwrap();
    assert!(
        rep_dm.passed,
        "dirichlet_multinomial_hier audit_plan failed: {rep_dm:#?}"
    );

    // 4. Markov potential += normal_lpdf Lift: v09_brownian_motion_missing (32D -> 2D)
    let m_bm = compile_source(
        BROWNIAN_MOTION_MISSING_NUM,
        &reg,
        Some("v09_brownian_motion_missing"),
    )
    .unwrap();
    let p_bm = compile_plan(&m_bm, CompileOptions::default()).unwrap();
    assert_eq!(p_bm.dynamic_block_eliminations.len(), 1);
    assert_eq!(
        p_bm.dynamic_block_eliminations[0].certificate.rule_id,
        RULE_DYNAMIC_BLOCK_MARGINAL
    );
    let rep_bm = audit_plan(&p_bm, &brownian_missing_data()).unwrap();
    assert!(
        rep_bm.passed,
        "v09_brownian_motion_missing audit_plan failed: {rep_bm:#?}"
    );
}

#[test]
fn wave1a_five_seed_posterior_moment_and_quantile_parity() {
    assert_five_seed_posterior_parity(
        EFRON_MORRIS_NUM,
        Some("v09_efron_morris_baseball"),
        &efron_morris_data(),
        20,
        2,
        &[("m", 0), ("phi", 0), ("phi", 8), ("phi", 17)],
        0.22,
        "v09_efron_morris_baseball",
    );

    assert_five_seed_posterior_parity(
        GAMMA_POISSON_EXPOSURE_NUM,
        None,
        &gamma_poisson_data(),
        3,
        2,
        &[("alpha", 0), ("beta", 0), ("lam", 0)],
        0.18,
        "gamma_poisson_exposure",
    );

    assert_five_seed_posterior_parity(
        DIRICHLET_MULTINOMIAL_NUM,
        None,
        &dirichlet_multinomial_data(),
        13,
        4,
        &[("alpha", 0), ("alpha", 2), ("p", 0), ("p", 5), ("p", 11)],
        0.18,
        "dirichlet_multinomial_hier",
    );

    assert_five_seed_posterior_parity(
        BROWNIAN_MOTION_MISSING_NUM,
        Some("v09_brownian_motion_missing"),
        &brownian_missing_data(),
        32,
        2,
        &[
            ("innovation_noise_scale", 0),
            ("observation_noise_scale", 0),
            ("locs", 0),
            ("locs", 14),
            ("locs", 29),
        ],
        0.25,
        "v09_brownian_motion_missing",
    );
}

#[test]
#[ignore = "5-seed release ESS/s ablation: run with `CARGO_INCREMENTAL=0 cargo test --release -p numenomics-lower --test integration bench_v010_wave1a_ablation -- --ignored --nocapture`"]
fn bench_v010_wave1a_ablation() {
    use std::time::Instant;

    let reg = ModuleRegistry::new();
    let min_ess = |out: &numenomics_lower::SampleOutput| -> f64 {
        out.summaries
            .iter()
            .filter_map(|s| s.ess_bulk)
            .fold(f64::INFINITY, f64::min)
    };
    let eval_us = |post: &ReducedPosterior, iters: usize| -> f64 {
        let q = vec![-0.2; post.layout().total_dim];
        let mut g = vec![0.0; q.len()];
        let mut ev = post.evaluator();
        for _ in 0..20 {
            let _ = ev.value_grad(&q, &mut g);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            assert!(matches!(ev.value_grad(&q, &mut g), Outcome::Finite(_)));
        }
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    let cases: Vec<(&str, &str, Option<&str>, BoundData)> = vec![
        (
            "v09_efron_morris_baseball",
            EFRON_MORRIS_NUM,
            Some("v09_efron_morris_baseball"),
            efron_morris_data(),
        ),
        (
            "gamma_poisson_exposure",
            GAMMA_POISSON_EXPOSURE_NUM,
            None,
            gamma_poisson_data(),
        ),
        (
            "dirichlet_multinomial_hier",
            DIRICHLET_MULTINOMIAL_NUM,
            None,
            dirichlet_multinomial_data(),
        ),
        (
            "v09_brownian_motion_missing",
            BROWNIAN_MOTION_MISSING_NUM,
            Some("v09_brownian_motion_missing"),
            brownian_missing_data(),
        ),
    ];

    let seeds = [11_u64, 22, 33, 44, 55];
    println!("\n=== v0.10.0 Wave 1A 5-Seed Ablation (uncollapsed vs collapsed) ===");
    for (name, src, mname, data) in cases {
        let model = compile_source(src, &reg, mname).unwrap();
        let post_u = ReducedPosterior::bind(compile_black_box(&model).unwrap(), &data).unwrap();
        let post_c = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).unwrap(),
            &data,
        )
        .unwrap();

        let us_u = eval_us(&post_u, 2000);
        let us_c = eval_us(&post_c, 2000);

        let mut ess_s_u = Vec::with_capacity(seeds.len());
        let mut ess_s_c = Vec::with_capacity(seeds.len());
        let mut min_ess_u_all = Vec::with_capacity(seeds.len());
        let mut min_ess_c_all = Vec::with_capacity(seeds.len());

        for &seed in &seeds {
            let cfg = SampleConfig {
                n_chains: 4,
                n_warmup: 500,
                n_draws: 500,
                seed,
            };
            let t0 = Instant::now();
            let out_u = sample_posterior(&post_u, &cfg, &format!("{name}_u")).unwrap();
            let dt_u = t0.elapsed().as_secs_f64();
            let me_u = min_ess(&out_u);
            min_ess_u_all.push(me_u);
            ess_s_u.push(me_u / dt_u);

            let t1 = Instant::now();
            let out_c = sample_posterior(&post_c, &cfg, &format!("{name}_c")).unwrap();
            let dt_c = t1.elapsed().as_secs_f64();
            let me_c = min_ess(&out_c);
            min_ess_c_all.push(me_c);
            ess_s_c.push(me_c / dt_c);
        }

        ess_s_u.sort_by(f64::total_cmp);
        ess_s_c.sort_by(f64::total_cmp);
        let med_u = ess_s_u[2];
        let med_c = ess_s_c[2];
        let mean_u = ess_s_u.iter().sum::<f64>() / 5.0;
        let mean_c = ess_s_c.iter().sum::<f64>() / 5.0;
        let speedup = med_c / med_u.max(1e-9);
        println!(
            "{name:<28} D: {:>2} -> {:>2} | eval_us: {us_u:>6.2} -> {us_c:>6.2} | \
             5-seed median min-ESS/s: {med_u:>8.1} -> {med_c:>8.1} ({speedup:.2}x) | \
             mean: {mean_u:>8.1} -> {mean_c:>8.1}",
            post_u.layout().total_dim,
            post_c.layout().total_dim,
        );
    }
}
