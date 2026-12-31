//! Integration tests for v0.10.0 Wave 1A structural passes (`pudding@7693f8fb`):
//! 1. Non-Gaussian Conjugacy (`NumenomicsPPL/V010StructuralPasses.lean`, Section 1):
//!    - Beta–Binomial (single, plated, `v09_efron_morris_baseball` `20D -> 2D`, `IndexedMap`)
//!    - Gamma–Poisson (`NegBin`, single & plated with optional exposure `e_i >= 0`)
//!    - Dirichlet–Multinomial (`K` categories, single & plated)
//! 2. Markov `potential += normal_lpdf` Lift:
//!    - `v09_brownian_motion_missing` (`32D -> 2D`, `potential += select(t == 0, normal_lpdf(...), normal_lpdf(...))`)
//!    - Difference form `normal_lpdf(x[t] - x[t - 1], 0.0, sigma)`
//!    - AR(1) with drift & distinct `t == 0` scale
//!    - Split two-factor form (`normal_lpdf(x[0], ...)` + `select(t == 0, 0.0, normal_lpdf(...))`)
//! 3. Strict soundness / negative controls & certificate tampering rejection.

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use numenomics_cert::{
    ConjugateFamily, RULE_CONJUGATE_BETA_BINOMIAL, RULE_CONJUGATE_DIRICHLET_MULTINOMIAL,
    RULE_CONJUGATE_GAMMA_POISSON, RULE_DYNAMIC_BLOCK_MARGINAL, THEOREM_CONJUGATE_BETA_BINOMIAL,
    THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL, THEOREM_CONJUGATE_GAMMA_POISSON,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::special::{HALF_LN_2PI, lgamma};
use numenomics_model::{KernelKind, Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReconstructScratch, ReducedPosterior,
    audit_normalization_provenance_with_data, compile_black_box, compile_plan,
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

fn assert_fd_grad_parity(post: &ReducedPosterior, q: &[f64], tol: f64, label: &str) {
    let mut ev = post.evaluator();
    let mut g = vec![0.0; q.len()];
    let Outcome::Finite(lp0) = ev.value_grad(q, &mut g) else {
        panic!("{label}: expected finite log-density at q={q:?}");
    };
    assert!(lp0.is_finite(), "{label}: non-finite lp0");
    let eps = 1e-4;
    let mut q_tmp = q.to_vec();
    let mut g_tmp = vec![0.0; q.len()];
    let mut eval_at = |idx: usize, delta: f64| -> f64 {
        q_tmp[idx] = q[idx] + delta;
        let Outcome::Finite(lp) = ev.value_grad(&q_tmp, &mut g_tmp) else {
            panic!("{label}: expected finite lp at delta={delta} coord {idx}");
        };
        q_tmp[idx] = q[idx];
        lp
    };
    for (i, &gi) in g.iter().enumerate() {
        let lp_p1 = eval_at(i, eps);
        let lp_m1 = eval_at(i, -eps);
        let lp_p2 = eval_at(i, 2.0 * eps);
        let lp_m2 = eval_at(i, -2.0 * eps);
        // 4th-order central difference: O(eps^4) truncation, tiny rounding error.
        let fd = (8.0 * (lp_p1 - lp_m1) - (lp_p2 - lp_m2)) / (12.0 * eps);
        let diff = (gi - fd).abs();
        let scale = 1.0_f64.max(fd.abs());
        assert!(
            diff <= tol * scale,
            "{label}: grad[{i}] analytic={gi} vs fd={fd} (diff={diff}, tol={})",
            tol * scale
        );
    }
}

/// Exact 1D Kalman filter marginal log-likelihood for linear-Gaussian AR(1)/RW chain with
/// missing observations: `x[0] ~ N(mu0, sd0^2)`, `x[t] ~ N(drift + phi * x[t-1], sd_step^2)`,
/// `y[t] ~ N(x[t], sd_obs^2)` at observed times.
fn kalman_chain_log_marginal(
    t_len: usize,
    obs_by_time: &[Option<f64>],
    mu0: f64,
    sd0: f64,
    drift: f64,
    phi: f64,
    sd_step: f64,
    sd_obs: f64,
) -> f64 {
    let mut m = mu0;
    let mut v = sd0 * sd0;
    let r = sd_obs * sd_obs;
    let q_var = sd_step * sd_step;
    let mut ll = 0.0;
    for (t, &obs) in obs_by_time.iter().enumerate().take(t_len) {
        if t > 0 {
            m = drift + phi * m;
            v = phi * phi * v + q_var;
        }
        if let Some(y) = obs {
            let s = v + r;
            let innov = y - m;
            ll += -HALF_LN_2PI - 0.5 * s.ln() - 0.5 * innov * innov / s;
            let k = v / s;
            m += k * innov;
            v *= 1.0 - k;
        }
    }
    ll
}

#[test]
fn beta_binomial_efron_morris_baseball_collapses_20d_to_2d_with_exact_logp_and_grad() {
    let reg = ModuleRegistry::new();
    let model = compile_source(EFRON_MORRIS_NUM, &reg, Some("v09_efron_morris_baseball"))
        .expect("compile v09_efron_morris_baseball");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");

    assert_eq!(
        plan.conjugate_eliminations.len(),
        1,
        "v09_efron_morris_baseball must fire Pass 4 Beta-Binomial conjugacy"
    );
    let conj = &plan.conjugate_eliminations[0];
    assert_eq!(conj.family, ConjugateFamily::BetaBinomial);
    assert_eq!(conj.eliminated_name, "phi");
    assert_eq!(conj.certificate.rule_id, RULE_CONJUGATE_BETA_BINOMIAL);
    assert_eq!(conj.certificate.theorem, THEOREM_CONJUGATE_BETA_BINOMIAL);
    plan.replay_certificates()
        .expect("certificate replay must pass");

    let data = BoundData::new()
        .with_dim("N", 18)
        .with_ints("at_bats", EFRON_MORRIS_AT_BATS.to_vec())
        .with_ints("hits", EFRON_MORRIS_HITS.to_vec());

    let explain = plan.explain(&data.dim_sizes);
    assert!(
        explain.contains("20 → 2 sampling dimensions"),
        "explain must report 20 → 2 reduction, got:\n{explain}"
    );

    let post = ReducedPosterior::bind(plan.clone(), &data).expect("bind collapsed");
    let uncollapsed = ReducedPosterior::bind(compile_black_box(&model).unwrap(), &data)
        .expect("bind uncollapsed");
    assert_eq!(uncollapsed.layout().total_dim, 20);
    assert_eq!(post.layout().total_dim, 2);

    // Check exact log-density against analytic Beta-Binomial formula + Pareto(1.5, 1) + uniform Jacobian.
    for &(u_m, u_k) in &[(-1.0, 2.5), (-0.4, 3.8), (0.2, 1.2)] {
        let q = [u_m, u_k];
        assert_fd_grad_parity(&post, &q, 1e-6, "efron_morris");

        let (theta, log_jac) = post.forward_transform(&q).expect("forward_transform");
        let m = theta[0];
        let kappa = theta[1];
        let alpha = m * kappa;
        let beta = (1.0 - m) * kappa;

        // Exact prior on (m, kappa) + exact Beta-Binomial marginal across all 18 players.
        let mut expected_lp = 1.5_f64.ln() - 2.5 * kappa.ln() + log_jac;
        for (&n_i, &y_i) in EFRON_MORRIS_AT_BATS.iter().zip(&EFRON_MORRIS_HITS) {
            let n = n_i as f64;
            let y = y_i as f64;
            let lc = lgamma(n + 1.0) - lgamma(y + 1.0) - lgamma(n - y + 1.0);
            expected_lp += lc + lgamma(alpha + beta) - lgamma(alpha) - lgamma(beta)
                + lgamma(alpha + y)
                + lgamma(beta + n - y)
                - lgamma(alpha + beta + n);
        }

        let mut ev = post.evaluator();
        let mut g = [0.0; 2];
        let Outcome::Finite(actual_lp) = ev.value_grad(&q, &mut g) else {
            panic!("expected finite lp");
        };
        assert!(
            (actual_lp - expected_lp).abs() < 1e-11,
            "efron_morris logp mismatch: actual={actual_lp} vs expected={expected_lp}"
        );

        // Verify exact reconstruction + flat zero-alloc reconstruction parity.
        let draw = post.reconstruct(&q, 42).expect("reconstruct");
        let phi = &draw.values["phi"];
        assert_eq!(phi.len(), 18);
        assert!(phi.iter().all(|&v| v > 0.0 && v < 1.0));

        let slots: Vec<(&str, usize)> = (0..18).map(|i| ("phi", i)).collect();
        let flat_plan = post
            .compile_flat_reconstruct_plan(&slots, &[])
            .expect("compile_flat_reconstruct_plan");
        let mut scratch = ReconstructScratch::default();
        let mut flat_row = vec![0.0; 18];
        post.reconstruct_flat_into(&q, 42, &flat_plan, &mut scratch, &mut flat_row)
            .expect("reconstruct_flat_into");
        for i in 0..18 {
            assert_eq!(
                phi[i].to_bits(),
                flat_row[i].to_bits(),
                "flat vs map reconstruct bit-parity at phi[{i}]"
            );
        }
    }

    // Tampered wrapper must be rejected by replay_certificates().
    let mut bad = plan;
    bad.conjugate_eliminations[0].rewrite.reconstruct.kind = KernelKind::Identity;
    assert!(
        bad.replay_certificates().is_err(),
        "tampered conjugate reconstruct kernel must be rejected"
    );
}

#[test]
fn beta_binomial_single_and_indexed_map_exact_marginal_and_provenance() {
    let reg = ModuleRegistry::new();

    // 1. Single scalar Beta-Binomial with hyperparameter `kappa` (`2D -> 1D`).
    let single_src = r"
model bb_single(n: int, y: int) {
    kappa: positive ~ gamma(2.0, 0.5)
    p: unit ~ beta(kappa, 2.0)
    observe y ~ binomial(n, p)
}
";
    let m_single = compile_source(single_src, &reg, None).unwrap();
    let p_single = compile_plan(&m_single, CompileOptions::default()).unwrap();
    assert_eq!(p_single.conjugate_eliminations.len(), 1);
    let d_single = BoundData::new()
        .with_ints("n", vec![12])
        .with_ints("y", vec![5]);
    assert_eq!(
        audit_normalization_provenance_with_data(&m_single, &d_single, false),
        NormalizationProvenance::Exact
    );
    let post_single = ReducedPosterior::bind(p_single, &d_single).unwrap();
    assert_eq!(post_single.layout().total_dim, 1);
    assert_fd_grad_parity(&post_single, &[0.3], 1e-8, "bb_single");

    // Verify exact marginal via numerical midpoint quadrature over p in (0, 1).
    let q = [0.3];
    let (theta, log_jac) = post_single.forward_transform(&q).unwrap();
    let kappa = theta[0];
    let mut ev = post_single.evaluator();
    let mut g = [0.0];
    let Outcome::Finite(lp_collapsed) = ev.value_grad(&q, &mut g) else {
        panic!("expected finite lp");
    };
    let m_quad = 20_000;
    let h = 1.0 / (m_quad as f64);
    let mut max_log = f64::NEG_INFINITY;
    let mut log_terms = Vec::with_capacity(m_quad);
    let lc = lgamma(13.0) - lgamma(6.0) - lgamma(8.0);
    let log_prior_k = 2.0 * 0.5_f64.ln() - lgamma(2.0) + kappa.ln() - 0.5 * kappa;
    for j in 0..m_quad {
        let p = (j as f64 + 0.5) * h;
        let lp_beta = lgamma(kappa + 2.0) - lgamma(kappa) - lgamma(2.0)
            + (kappa - 1.0) * p.ln()
            + (1.0 - p).ln();
        let lp_bin = lc + 5.0 * p.ln() + 7.0 * (1.0 - p).ln();
        let v = log_prior_k + log_jac + lp_beta + lp_bin;
        if v > max_log {
            max_log = v;
        }
        log_terms.push(v);
    }
    let quad_sum: f64 = log_terms.iter().map(|&v| (v - max_log).exp()).sum();
    let lp_quad = max_log + (quad_sum * h).ln();
    assert!(
        (lp_collapsed - lp_quad).abs() < 1e-7,
        "single Beta-Binomial collapsed={lp_collapsed} vs quadrature={lp_quad}"
    );
}

#[test]
fn gamma_poisson_single_plated_and_exposure_exact_marginal_and_grad() {
    let reg = ModuleRegistry::new();

    // Plated k-count Gamma-Poisson with heterogeneous exposure `e_i >= 0` (including `e_i = 0, y_i = 0`!).
    let src = r"
model gp_exposure[K](e: real[K], y: int[K]) {
    alpha: positive ~ exponential(1.0)
    beta: positive ~ exponential(1.0)
    lam: positive ~ gamma(alpha, beta)
    plate i in K {
        observe y[i] ~ poisson(e[i] * lam)
    }
}
";
    let model = compile_source(src, &reg, None).unwrap();
    let plan = compile_plan(&model, CompileOptions::default()).unwrap();
    assert_eq!(plan.conjugate_eliminations.len(), 1);
    let conj = &plan.conjugate_eliminations[0];
    assert_eq!(conj.family, ConjugateFamily::GammaPoisson);
    assert_eq!(conj.certificate.rule_id, RULE_CONJUGATE_GAMMA_POISSON);
    assert_eq!(conj.certificate.theorem, THEOREM_CONJUGATE_GAMMA_POISSON);
    plan.replay_certificates().unwrap();

    let e_vals = vec![0.5, 1.5, 2.25, 0.75, 3.0];
    let y_vals = vec![0_i64, 3, 5, 1, 8];
    let data = BoundData::new()
        .with_dim("K", 5)
        .with_reals("e", e_vals.clone())
        .with_ints("y", y_vals.clone());
    assert_eq!(
        audit_normalization_provenance_with_data(&model, &data, false),
        NormalizationProvenance::Exact
    );

    let post = ReducedPosterior::bind(plan.clone(), &data).unwrap();
    let uncollapsed = ReducedPosterior::bind(compile_black_box(&model).unwrap(), &data).unwrap();
    assert_eq!(uncollapsed.layout().total_dim, 3);
    assert_eq!(post.layout().total_dim, 2);

    let q = [0.7, -0.3];
    assert_fd_grad_parity(&post, &q, 1e-8, "gamma_poisson_exposure");

    let (theta, log_jac) = post.forward_transform(&q).unwrap();
    let alpha = theta[0];
    let beta = theta[1];
    let sum_y: f64 = y_vals.iter().map(|&v| v as f64).sum();
    let sum_e: f64 = e_vals.iter().sum();
    let log_const: f64 = y_vals
        .iter()
        .zip(&e_vals)
        .map(|(&yi, &ei)| {
            let yf = yi as f64;
            (if yi > 0 { yf * ei.ln() } else { 0.0 }) - lgamma(yf + 1.0)
        })
        .sum();
    // Exact `negBinProdMarginal` from `V010StructuralPasses.lean` + Exp(1) priors on alpha, beta.
    let expected_lp = (-alpha) + (-beta) + log_jac + log_const + alpha * beta.ln() - lgamma(alpha)
        + lgamma(alpha + sum_y)
        - (alpha + sum_y) * (beta + sum_e).ln();

    let mut ev = post.evaluator();
    let mut g = [0.0; 2];
    let Outcome::Finite(actual_lp) = ev.value_grad(&q, &mut g) else {
        panic!("expected finite gamma-poisson lp");
    };
    assert!(
        (actual_lp - expected_lp).abs() < 1e-11,
        "gamma-poisson exposure logp mismatch: actual={actual_lp} vs expected={expected_lp}"
    );

    // Non-positive exposure (`e_i = 0.0`) matches `RefInterpreter` `Poisson(0)` -> OutsideSupport!
    let bad_data = BoundData::new()
        .with_dim("K", 5)
        .with_reals("e", vec![0.0, 1.5, 2.25, 0.75, 3.0])
        .with_ints("y", vec![0, 3, 5, 1, 8]);
    let bad_post = ReducedPosterior::bind(plan, &bad_data).unwrap();
    let mut bad_ev = bad_post.evaluator();
    assert!(matches!(
        bad_ev.value_grad(&q, &mut g),
        Outcome::OutsideSupport
    ));

    // Plated G-group Gamma-Poisson with IndexedMap & unit implicit exposure (`poisson(lam[grp[i]])`).
    let grp_src = r"
model gp_grouped[G, N](grp: index[G][N], y: int[N]) {
    alpha: positive ~ gamma(2.0, 1.0)
    beta: positive ~ gamma(2.0, 1.0)
    plate g in G {
        lam[g]: positive ~ gamma(alpha, beta)
    }
    plate i in N {
        observe y[i] ~ poisson(lam[grp[i]])
    }
}
";
    let m_grp = compile_source(grp_src, &reg, None).unwrap();
    let p_grp = compile_plan(&m_grp, CompileOptions::default()).unwrap();
    assert_eq!(p_grp.conjugate_eliminations.len(), 1);
    let d_grp = BoundData::new()
        .with_dim("G", 4)
        .with_dim("N", 8)
        .with_indices("grp", &[0, 0, 1, 1, 2, 2, 2, 3])
        .with_ints("y", vec![2, 4, 0, 1, 5, 3, 2, 7]);
    let post_grp = ReducedPosterior::bind(p_grp, &d_grp).unwrap();
    assert_eq!(post_grp.layout().total_dim, 2);
    assert_fd_grad_parity(&post_grp, &[0.2, -0.4], 1e-8, "gamma_poisson_grouped");
    let draw = post_grp.reconstruct(&[0.2, -0.4], 77).unwrap();
    assert_eq!(draw.values["lam"].len(), 4);
    assert!(draw.values["lam"].iter().all(|&v| v > 0.0 && v.is_finite()));
}

#[test]
fn dirichlet_multinomial_single_and_plated_exact_marginal_and_grad() {
    let reg = ModuleRegistry::new();

    // Plated G-group Dirichlet-Multinomial with K=4 categories (`4*(K-1) + K = 16D -> 4D`!).
    let src = r"
model dm_plated[G, K = 4](y: int[G, K]) {
    plate k in K {
        alpha[k]: positive ~ gamma(2.0, 1.0)
    }
    plate g in G {
        p[g]: simplex[K] ~ dirichlet(alpha)
        observe y[g] ~ multinomial(p[g])
    }
}
";
    let model = compile_source(src, &reg, None).unwrap();
    let plan = compile_plan(&model, CompileOptions::default()).unwrap();
    assert_eq!(plan.conjugate_eliminations.len(), 1);
    let conj = &plan.conjugate_eliminations[0];
    assert_eq!(conj.family, ConjugateFamily::DirichletMultinomial);
    assert_eq!(
        conj.certificate.rule_id,
        RULE_CONJUGATE_DIRICHLET_MULTINOMIAL
    );
    assert_eq!(
        conj.certificate.theorem,
        THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL
    );
    plan.replay_certificates().unwrap();

    let y_counts = vec![
        3_i64, 5, 1, 2, // group 0
        0, 4, 6, 1, // group 1
        2, 2, 2, 8, // group 2
    ];
    let data = BoundData::new()
        .with_dim("G", 3)
        .with_dim("K", 4)
        .with_ints("y", y_counts.clone());
    assert_eq!(
        audit_normalization_provenance_with_data(&model, &data, false),
        NormalizationProvenance::Exact
    );

    let post = ReducedPosterior::bind(plan, &data).unwrap();
    let uncollapsed = ReducedPosterior::bind(compile_black_box(&model).unwrap(), &data).unwrap();
    // 3 * (4 - 1) + 4 = 13 -> 4!
    assert_eq!(uncollapsed.layout().total_dim, 13);
    assert_eq!(post.layout().total_dim, 4);

    let q = [0.2, -0.3, 0.5, 0.1];
    assert_fd_grad_parity(&post, &q, 1e-8, "dirichlet_multinomial_plated");

    let (theta, log_jac) = post.forward_transform(&q).unwrap();
    let alpha = &theta[0..4];
    let sum_a: f64 = alpha.iter().sum();
    // Gamma(2, 1) prior on alpha[k] + exact Dirichlet-Multinomial marginal across 3 groups.
    let mut expected_lp = log_jac;
    for &ak in alpha {
        expected_lp += -lgamma(2.0) + ak.ln() - ak;
    }
    for g_idx in 0..3 {
        let row = &y_counts[g_idx * 4..(g_idx + 1) * 4];
        let n_g: f64 = row.iter().map(|&v| v as f64).sum();
        let lc = lgamma(n_g + 1.0) - row.iter().map(|&v| lgamma(v as f64 + 1.0)).sum::<f64>();
        let mut grp_lp = lc + lgamma(sum_a) - lgamma(sum_a + n_g);
        for k in 0..4 {
            grp_lp += lgamma(alpha[k] + row[k] as f64) - lgamma(alpha[k]);
        }
        expected_lp += grp_lp;
    }

    let mut ev = post.evaluator();
    let mut grad = [0.0; 4];
    let Outcome::Finite(actual_lp) = ev.value_grad(&q, &mut grad) else {
        panic!("expected finite DM lp");
    };
    assert!(
        (actual_lp - expected_lp).abs() < 1e-11,
        "dirichlet-multinomial logp mismatch: actual={actual_lp} vs expected={expected_lp}"
    );

    let draw = post.reconstruct(&q, 123).unwrap();
    let p_draw = &draw.values["p"];
    assert_eq!(p_draw.len(), 12);
    for g_idx in 0..3 {
        let row = &p_draw[g_idx * 4..(g_idx + 1) * 4];
        assert!(row.iter().all(|&v| v > 0.0 && v < 1.0));
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
}

#[test]
fn markov_potential_normal_lpdf_lift_brownian_motion_missing_32d_to_2d() {
    let reg = ModuleRegistry::new();
    let model = compile_source(
        BROWNIAN_MOTION_MISSING_NUM,
        &reg,
        Some("v09_brownian_motion_missing"),
    )
    .expect("compile v09_brownian_motion_missing");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");

    assert_eq!(
        plan.dynamic_block_eliminations.len(),
        1,
        "v09_brownian_motion_missing must collapse via Pass 4 DynamicBlock Markov potential lift"
    );
    let db = &plan.dynamic_block_eliminations[0];
    assert_eq!(db.certificate.rule_id, RULE_DYNAMIC_BLOCK_MARGINAL);
    assert_eq!(db.vars.len(), 1);
    assert_eq!(db.vars[0].name, "locs");
    assert!(db.vars[0].markov_prior.is_some());
    plan.replay_certificates()
        .expect("Markov potential lift certificate must replay cleanly");

    // Missing middle t = 10..20 (`T = 30, N_obs = 20`), active dims `32 -> 2`!
    let obs_indices: Vec<usize> = (0..30).filter(|&t| !(10..20).contains(&t)).collect();
    let obs_values: Vec<f64> = obs_indices
        .iter()
        .map(|&t| 0.25 * ((t as f64) * 0.3).sin() + 0.03 * (t as f64))
        .collect();
    let mut obs_by_time = vec![None; 30];
    for (&t, &y) in obs_indices.iter().zip(&obs_values) {
        obs_by_time[t] = Some(y);
    }
    let data = BoundData::new()
        .with_dim("T", 30)
        .with_dim("N_obs", obs_indices.len())
        .with_indices("obs_indices", &obs_indices)
        .with_reals("obs_values", obs_values);

    let explain = plan.explain(&data.dim_sizes);
    assert!(
        explain.contains("32 → 2 sampling dimensions"),
        "explain must report 32 → 2 reduction, got:\n{explain}"
    );

    let post = ReducedPosterior::bind(plan, &data).expect("bind collapsed brownian");
    let uncollapsed = ReducedPosterior::bind(compile_black_box(&model).unwrap(), &data)
        .expect("bind uncollapsed brownian");
    assert_eq!(uncollapsed.layout().total_dim, 32);
    assert_eq!(post.layout().total_dim, 2);

    for &q in &[[-1.2, -0.9], [-0.3, -1.5], [0.4, 0.2]] {
        assert_fd_grad_parity(&post, &q, 1e-8, "v09_brownian_motion_missing");
        let (theta, log_jac) = post.forward_transform(&q).unwrap();
        let sd_innov = theta[0];
        let sd_obs = theta[1];

        // LogNormal(0, 2) priors on sd_innov & sd_obs + exact Kalman filter marginal.
        let lp_ln = |x: f64| -x.ln() - HALF_LN_2PI - 2.0_f64.ln() - 0.5 * (x.ln() / 2.0).powi(2);
        let expected_lp = lp_ln(sd_innov)
            + lp_ln(sd_obs)
            + log_jac
            + kalman_chain_log_marginal(
                30,
                &obs_by_time,
                0.0,
                sd_innov,
                0.0,
                1.0,
                sd_innov,
                sd_obs,
            );

        let mut ev = post.evaluator();
        let mut g = [0.0; 2];
        let Outcome::Finite(actual_lp) = ev.value_grad(&q, &mut g) else {
            panic!("expected finite brownian lp");
        };
        assert!(
            (actual_lp - expected_lp).abs() < 1e-10,
            "brownian_motion_missing logp mismatch: actual={actual_lp} vs expected={expected_lp}"
        );
    }
}

#[test]
fn markov_potential_normal_lpdf_lift_difference_ar1_and_split_forms() {
    let reg = ModuleRegistry::new();

    // 1. Difference form `normal_lpdf(x[t] - x[t - 1], 0.0, sigma)` + distinct init sd & AR(1) drift.
    let ar1_diff_src = r"
model ar1_diff_pot[seq T = 16, N_obs](
    obs_indices: index[T][N_obs],
    obs_values: real[N_obs]
) {
    mu0 ~ normal(0.0, 2.0)
    drift ~ normal(0.0, 1.0)
    phi: interval(-0.99, 0.99) ~ uniform(-0.99, 0.99)
    sd0: positive ~ half_normal(2.0)
    sd_step: positive ~ half_normal(1.0)
    sd_obs: positive ~ half_normal(1.0)
    x: real[T] ~ flat()

    plate t in T {
        potential(x, mu0, drift, phi, sd0, sd_step) += select(
            t == 0,
            normal_lpdf(x[0] - mu0, 0.0, sd0),
            normal_lpdf(x[t] - phi * x[t - 1], drift, sd_step)
        )
    }
    plate n in N_obs {
        observe obs_values[n] ~ normal(x[obs_indices[n]], sd_obs)
    }
}
";
    let m_ar1 = compile_source(ar1_diff_src, &reg, None).unwrap();
    let p_ar1 = compile_plan(&m_ar1, CompileOptions::default()).unwrap();
    assert_eq!(p_ar1.dynamic_block_eliminations.len(), 1);
    p_ar1.replay_certificates().unwrap();

    let obs_idx: Vec<usize> = vec![0, 1, 2, 3, 8, 9, 10, 13, 14, 15];
    let obs_vals: Vec<f64> = obs_idx
        .iter()
        .map(|&t| 0.4 + 0.2 * ((t as f64) * 0.5).cos())
        .collect();
    let mut obs_by_time = vec![None; 16];
    for (&t, &y) in obs_idx.iter().zip(&obs_vals) {
        obs_by_time[t] = Some(y);
    }
    let data = BoundData::new()
        .with_dim("T", 16)
        .with_dim("N_obs", obs_idx.len())
        .with_indices("obs_indices", &obs_idx)
        .with_reals("obs_values", obs_vals);

    let post_ar1 = ReducedPosterior::bind(p_ar1, &data).unwrap();
    assert_eq!(post_ar1.layout().total_dim, 6);
    let q = [0.2, -0.1, 0.6, -0.2, -0.5, -0.4];
    assert_fd_grad_parity(&post_ar1, &q, 1e-8, "ar1_diff_pot");

    // 2. Split two-factor form: unplated `normal_lpdf(x[0], 0.0, sd0)` + plated `select(t > 0, normal_lpdf(x[t] - x[t-1], 0.0, sd_step), 0.0)`.
    let split_src = r"
model split_rw_pot[seq T = 16, N_obs](
    obs_indices: index[T][N_obs],
    obs_values: real[N_obs]
) {
    sd0: positive ~ log_normal(0.0, 1.0)
    sd_step: positive ~ log_normal(0.0, 1.0)
    sd_obs: positive ~ log_normal(0.0, 1.0)
    x: real[T] ~ flat()

    potential(x, sd0) += normal_lpdf(x[0], 0.0, sd0)
    plate t in T {
        potential(x, sd_step) += select(
            t > 0,
            normal_lpdf(x[t] - x[t - 1], 0.0, sd_step),
            0.0
        )
    }
    plate n in N_obs {
        observe obs_values[n] ~ normal(x[obs_indices[n]], sd_obs)
    }
}
";
    let m_split = compile_source(split_src, &reg, None).unwrap();
    let p_split = compile_plan(&m_split, CompileOptions::default()).unwrap();
    assert_eq!(p_split.dynamic_block_eliminations.len(), 1);
    p_split.replay_certificates().unwrap();

    let post_split = ReducedPosterior::bind(p_split, &data).unwrap();
    assert_eq!(post_split.layout().total_dim, 3);
    let q_s = [-0.3, -0.7, -0.5];
    assert_fd_grad_parity(&post_split, &q_s, 1e-8, "split_rw_pot");

    let (theta_s, log_jac_s) = post_split.forward_transform(&q_s).unwrap();
    let lp_ln1 = |x: f64| -x.ln() - HALF_LN_2PI - 0.5 * x.ln().powi(2);
    let expected_s = lp_ln1(theta_s[0])
        + lp_ln1(theta_s[1])
        + lp_ln1(theta_s[2])
        + log_jac_s
        + kalman_chain_log_marginal(
            16,
            &obs_by_time,
            0.0,
            theta_s[0],
            0.0,
            1.0,
            theta_s[1],
            theta_s[2],
        );
    let mut ev_s = post_split.evaluator();
    let mut g_s = [0.0; 3];
    let Outcome::Finite(actual_s) = ev_s.value_grad(&q_s, &mut g_s) else {
        panic!("expected finite split rw lp");
    };
    assert!(
        (actual_s - expected_s).abs() < 1e-10,
        "split rw logp mismatch: actual={actual_s} vs expected={expected_s}"
    );
}

#[test]
fn soundness_negative_controls_refuse_unsound_conjugate_and_markov_lifts() {
    let reg = ModuleRegistry::new();

    // 1. Extra downstream use of Beta latent `phi` in another factor -> MUST NOT collapse!
    let extra_use_beta = r"
model extra_use_beta[N](n: int[N], y: int[N], z: real[N]) {
    plate i in N {
        phi[i]: unit ~ beta(2.0, 3.0)
        observe y[i] ~ binomial(n[i], phi[i])
        observe z[i] ~ normal(phi[i], 0.5)
    }
}
";
    let p1 = compile_plan(
        &compile_source(extra_use_beta, &reg, None).unwrap(),
        CompileOptions::default(),
    )
    .unwrap();
    assert!(
        p1.conjugate_eliminations.is_empty(),
        "extra downstream use of Beta latent must refuse conjugacy"
    );

    // 2. Non-conjugate link `binomial_logit` with Beta prior -> MUST NOT collapse!
    let non_conj_link = r"
model non_conj_link[N](n: int[N], y: int[N]) {
    plate i in N {
        phi[i]: unit ~ beta(2.0, 3.0)
        observe y[i] ~ binomial_logit(n[i], phi[i])
    }
}
";
    let p2 = compile_plan(
        &compile_source(non_conj_link, &reg, None).unwrap(),
        CompileOptions::default(),
    )
    .unwrap();
    assert!(
        p2.conjugate_eliminations.is_empty(),
        "non-conjugate binomial_logit link must refuse conjugacy"
    );

    // 3. Non-conjugate link `poisson_log` with Gamma prior -> MUST NOT collapse!
    let non_conj_pois = r"
model non_conj_pois[N](y: int[N]) {
    lam: positive ~ gamma(2.0, 1.0)
    plate i in N {
        observe y[i] ~ poisson_log(lam)
    }
}
";
    let p3 = compile_plan(
        &compile_source(non_conj_pois, &reg, None).unwrap(),
        CompileOptions::default(),
    )
    .unwrap();
    assert!(
        p3.conjugate_eliminations.is_empty(),
        "non-conjugate poisson_log link must refuse conjugacy"
    );

    // 4. Parameter-dependent exposure `theta * lam` in Gamma-Poisson -> MUST NOT collapse!
    let param_exposure = r"
model param_exposure[N](y: int[N]) {
    theta: positive ~ exponential(1.0)
    lam: positive ~ gamma(2.0, 1.0)
    plate i in N {
        observe y[i] ~ poisson(theta * lam)
    }
}
";
    let p4 = compile_plan(
        &compile_source(param_exposure, &reg, None).unwrap(),
        CompileOptions::default(),
    )
    .unwrap();
    assert!(
        p4.conjugate_eliminations.is_empty(),
        "parameter-dependent exposure must refuse Gamma-Poisson conjugacy"
    );

    // 5. Truncated non-natural support (`lower(1.0)` on Gamma) -> MUST NOT collapse!
    let truncated_gamma = r"
model truncated_gamma[N](y: int[N]) {
    lam: lower(1.0) ~ gamma(2.0, 1.0)
    plate i in N {
        observe y[i] ~ poisson(lam)
    }
}
";
    let p5 = compile_plan(
        &compile_source(truncated_gamma, &reg, None).unwrap(),
        CompileOptions::default(),
    )
    .unwrap();
    assert!(
        p5.conjugate_eliminations.is_empty(),
        "truncated non-natural support must refuse conjugacy"
    );

    // 6. Unproved positivity on prior hyperparameter (`a` unconstrained real) -> MUST NOT collapse!
    let unproved_pos = r"
model unproved_pos[N](n: int[N], y: int[N]) {
    a ~ normal(2.0, 1.0)
    plate i in N {
        phi[i]: unit ~ beta(a, 2.0)
        observe y[i] ~ binomial(n[i], phi[i])
    }
}
";
    let p6 = compile_plan(
        &compile_source(unproved_pos, &reg, None).unwrap(),
        CompileOptions::default(),
    )
    .unwrap();
    assert!(
        p6.conjugate_eliminations.is_empty(),
        "unconstrained real hyperparameter must refuse Beta-Binomial conjugacy"
    );

    // 7. Extra downstream use of Dirichlet simplex latent -> MUST NOT collapse!
    let extra_use_dir = r"
model extra_use_dir[K = 3](y: int[K]) {
    p: simplex[K] ~ dirichlet(vec_like(y, 1.0, 1.0, 1.0))
    observe y ~ multinomial(p)
    potential(p) += -sum(p * p)
}
";
    let p7 = compile_plan(
        &compile_source(extra_use_dir, &reg, None).unwrap(),
        CompileOptions::default(),
    )
    .unwrap();
    assert!(
        p7.conjugate_eliminations.is_empty(),
        "extra potential touching Dirichlet latent must refuse conjugacy"
    );

    // 8. Markov potential with non-unit Jacobian scaling `2.0 * x[t] - x[t - 1]` -> MUST NOT lift!
    let non_unit_markov = r"
model non_unit_markov[seq T = 10](y: real[T]) {
    sd: positive ~ half_normal(1.0)
    sd_obs: positive ~ half_normal(1.0)
    x: real[T] ~ flat()
    plate t in T {
        potential(x, sd) += select(
            t == 0,
            normal_lpdf(x[0], 0.0, sd),
            normal_lpdf(2.0 * x[t] - x[t - 1], 0.0, sd)
        )
        observe y[t] ~ normal(x[t], sd_obs)
    }
}
";
    let p8 = compile_plan(
        &compile_source(non_unit_markov, &reg, None).unwrap(),
        CompileOptions::default(),
    )
    .unwrap();
    assert!(
        p8.dynamic_block_eliminations.is_empty(),
        "non-unit scale on x[t] inside normal_lpdf must refuse Markov potential lift"
    );

    // 9. Markov potential with extra non-Gaussian downstream factor touching `x` -> MUST NOT lift!
    let extra_use_markov = r"
model extra_use_markov[seq T = 10](y: real[T], c: int[T]) {
    sd: positive ~ half_normal(1.0)
    sd_obs: positive ~ half_normal(1.0)
    x: real[T] ~ flat()
    plate t in T {
        potential(x, sd) += select(
            t == 0,
            normal_lpdf(x[0], 0.0, sd),
            normal_lpdf(x[t], x[t - 1], sd)
        )
        observe y[t] ~ normal(x[t], sd_obs)
        observe c[t] ~ poisson_log(x[t])
    }
}
";
    let p9 = compile_plan(
        &compile_source(extra_use_markov, &reg, None).unwrap(),
        CompileOptions::default(),
    )
    .unwrap();
    assert!(
        p9.dynamic_block_eliminations.is_empty(),
        "extra non-Gaussian factor touching Markov chain must refuse lift"
    );
}
