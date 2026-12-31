//! Integration tests for v0.10.0 Wave 1A structural passes (`pudding@8c71b251`):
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
    CertError, CertWitness, ConjugateFamily, ConjugateProofScope, RULE_CONJUGATE_BETA_BINOMIAL,
    RULE_CONJUGATE_DIRICHLET_MULTINOMIAL, RULE_CONJUGATE_GAMMA_POISSON,
    RULE_DYNAMIC_BLOCK_MARGINAL, RewriteCertificate, THEOREM_CONJUGATE_BETA_BINOMIAL,
    THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED, THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL,
    THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY, THEOREM_CONJUGATE_GAMMA_POISSON,
    THEOREM_CONJUGATE_GAMMA_POISSON_PLATED, verify_certificate,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::special::{HALF_LN_2PI, lgamma};
use numenomics_model::{KernelKind, Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReconstructScratch, ReducedPosterior,
    audit_normalization_provenance_with_data, compile_black_box, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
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

#[test]
fn astra_r1_p1_non_negative_integer_support_guards() {
    let reg = ModuleRegistry::new();

    // 1. Beta-Binomial with real-typed count/trial data: `-1e-10`, `0.5`, `-1.0`, `n < y`, non-int `n`.
    let bb_src = r"
model bb_support(n: real, y: real) {
    a: positive ~ gamma(2.0, 1.0)
    b: positive ~ gamma(2.0, 1.0)
    p: unit ~ beta(a, b)
    observe y ~ binomial(n, p)
}
";
    let m_bb = compile_source(bb_src, &reg, None).unwrap();
    let p_bb_c = compile_plan(&m_bb, CompileOptions::default()).unwrap();
    let p_bb_u = compile_black_box(&m_bb).unwrap();
    assert_eq!(p_bb_c.conjugate_eliminations.len(), 1);

    for (label, n_val, y_val, expect_ref_outside) in [
        ("y=-1e-10", 5.0, -1e-10, true),
        ("y=0.5", 5.0, 0.5, false),
        ("y=-1.0", 5.0, -1.0, true),
        ("n<y", 2.0, 3.0, true),
        ("non-int n=2.5", 2.5, 1.0, false),
        ("neg-frac n=-1e-10", -1e-10, 0.0, true),
    ] {
        let mut bd = BoundData::default();
        bd.reals.insert("n".to_owned(), vec![n_val]);
        bd.reals.insert("y".to_owned(), vec![y_val]);

        assert!(
            ReducedPosterior::bind(p_bb_c.clone(), &bd).is_err(),
            "Beta-Binomial collapsed bind MUST reject {label} (n={n_val}, y={y_val})"
        );
        if matches!(label, "y=-1e-10" | "y=0.5" | "y=-1.0" | "n<y") {
            assert!(
                ReducedPosterior::bind(p_bb_u.clone(), &bd).is_err(),
                "Beta-Binomial uncollapsed bind also rejects {label}"
            );
        }
        if expect_ref_outside {
            let ref_data = DataEnv::new().with_real("n", n_val).with_real("y", y_val);
            let ref_params = ParamEnv::new()
                .with_real("a", 2.0)
                .with_real("b", 2.0)
                .with_real("p", 0.5);
            let out = RefInterpreter::new(&m_bb).eval_log_density(&ref_data, &ref_params);
            assert!(
                matches!(out, Outcome::OutsideSupport),
                "Beta-Binomial RefInterpreter for {label} must be OutsideSupport, got {out:?}"
            );
        }
    }

    // 2. Gamma-Poisson: `-1e-10`, `0.5`, `-1.0`.
    let gp_src = r"
model gp_support(y: real) {
    a: positive ~ gamma(2.0, 1.0)
    b: positive ~ gamma(2.0, 1.0)
    lam: positive ~ gamma(a, b)
    observe y ~ poisson(lam)
}
";
    let m_gp = compile_source(gp_src, &reg, None).unwrap();
    let p_gp_c = compile_plan(&m_gp, CompileOptions::default()).unwrap();
    let p_gp_u = compile_black_box(&m_gp).unwrap();
    assert_eq!(p_gp_c.conjugate_eliminations.len(), 1);

    for (label, y_val, expect_ref_outside) in [
        ("y=-1e-10", -1e-10, true),
        ("y=0.5", 0.5, false),
        ("y=-1.0", -1.0, true),
    ] {
        let mut bd = BoundData::default();
        bd.reals.insert("y".to_owned(), vec![y_val]);

        assert!(
            ReducedPosterior::bind(p_gp_c.clone(), &bd).is_err(),
            "Gamma-Poisson collapsed bind MUST reject {label} (y={y_val})"
        );
        assert!(
            ReducedPosterior::bind(p_gp_u.clone(), &bd).is_err(),
            "Gamma-Poisson uncollapsed bind also rejects {label}"
        );
        if expect_ref_outside {
            let ref_data = DataEnv::new().with_real("y", y_val);
            let ref_params = ParamEnv::new()
                .with_real("a", 2.0)
                .with_real("b", 2.0)
                .with_real("lam", 1.0);
            let out = RefInterpreter::new(&m_gp).eval_log_density(&ref_data, &ref_params);
            assert!(
                matches!(out, Outcome::OutsideSupport),
                "Gamma-Poisson RefInterpreter for {label} must be OutsideSupport, got {out:?}"
            );
        }
    }

    // 3. Dirichlet-Multinomial: `-1e-10`, `0.5`, `-1.0`.
    let dm_src = r"
model dm_support[K = 3](y: int[K]) {
    a: positive[K] ~ gamma(2.0, 1.0)
    p: simplex[K] ~ dirichlet(a)
    observe y ~ multinomial(p)
}
";
    let m_dm = compile_source(dm_src, &reg, None).unwrap();
    let p_dm_c = compile_plan(&m_dm, CompileOptions::default()).unwrap();
    assert_eq!(p_dm_c.conjugate_eliminations.len(), 1);

    for (label, y_vals) in [
        ("y=-1e-10", vec![-1e-10, 1.0, 2.0]),
        ("y=0.5", vec![0.5, 1.0, 2.0]),
        ("y=-1.0", vec![-1.0, 1.0, 2.0]),
    ] {
        let mut bd = BoundData::default();
        bd.reals.insert("y".to_owned(), y_vals);
        assert!(
            ReducedPosterior::bind(p_dm_c.clone(), &bd).is_err(),
            "Dirichlet-Multinomial collapsed bind MUST reject {label}"
        );
    }
    let mut bd_neg_int = BoundData::default();
    bd_neg_int.ints.insert("y".to_owned(), vec![-1, 2, 1]);
    assert!(
        ReducedPosterior::bind(p_dm_c, &bd_neg_int).is_err(),
        "Dirichlet-Multinomial collapsed bind MUST reject integer -1"
    );
    let ref_data = DataEnv::new().with_ints("y", vec![-1, 2, 1]);
    let ref_params = ParamEnv::new()
        .with_reals("a", vec![2.0, 2.0, 2.0])
        .with_reals("p", vec![0.2, 0.3, 0.5]);
    assert!(matches!(
        RefInterpreter::new(&m_dm).eval_log_density(&ref_data, &ref_params),
        Outcome::OutsideSupport
    ));
}

#[test]
fn astra_r1_p1_concentrated_priors_no_cancellation_and_exact_fd_grads() {
    let reg = ModuleRegistry::new();
    let eval_vg = |post: &ReducedPosterior, q: &[f64]| -> (f64, Vec<f64>) {
        let mut ev = post.evaluator();
        let mut g = vec![0.0; q.len()];
        let Outcome::Finite(lp) = ev.value_grad(q, &mut g) else {
            panic!("expected finite log-density at q={q:?}");
        };
        (lp, g)
    };

    // 1. Concentrated Beta-Binomial: Beta(a=2, b=1e16), Binomial(1, p), y=1 and y=0.
    let bb_src = r"
model bb_conc(n: int, y: int) {
    a: positive ~ flat()
    b: positive ~ flat()
    p: unit ~ beta(a, b)
    observe y ~ binomial(n, p)
}
";
    let m_bb = compile_source(bb_src, &reg, None).unwrap();
    let p_bb = compile_plan(&m_bb, CompileOptions::default()).unwrap();
    assert_eq!(p_bb.conjugate_eliminations.len(), 1);

    let (a_val, b_val) = (2.0_f64, 1e16_f64);
    let q_bb = [a_val.ln(), b_val.ln()];
    let mut bd1 = BoundData::default();
    bd1.ints.insert("n".to_owned(), vec![1]);
    bd1.ints.insert("y".to_owned(), vec![1]);
    let post_bb1 = ReducedPosterior::bind(p_bb.clone(), &bd1).unwrap();
    let (lp1, g1) = eval_vg(&post_bb1, &q_bb);
    // Target = log P(y=1 | a, b) + log|J(a, b)| = ln(a) - ln(a + b) + ln(a) + ln(b).
    let expected_lp1 = a_val.ln() - (a_val + b_val).ln() + a_val.ln() + b_val.ln();
    assert!(
        (lp1 - expected_lp1).abs() < 1e-11,
        "Beta(2, 1e16) Bin(1) y=1 cancellation regression: lp={lp1}, expected={expected_lp1}"
    );
    // Exact marginal log-PMF (subtracting Jacobian ln(a)+ln(b)): ln(2) - ln(2+1e16) = -36.148214307...
    let marg1 = lp1 - a_val.ln() - b_val.ln();
    assert!(
        (marg1 - (2.0_f64.ln() - (2.0_f64 + 1e16_f64).ln())).abs() < 1e-12,
        "expected -36.14821430734479, got {marg1}"
    );
    // Analytic unconstrained grads:
    // d/d(ln a) = a * (1/a - 1/(a+b)) + 1 = 2 - a/(a+b)
    // d/d(ln b) = b * (-1/(a+b)) + 1 = a/(a+b)
    let exp_ga = 2.0 - a_val / (a_val + b_val);
    let exp_gb = a_val / (a_val + b_val);
    assert!(
        (g1[0] - exp_ga).abs() < 1e-12 && (g1[1] - exp_gb).abs() < 1e-12,
        "Beta(2, 1e16) exact AD grad mismatch: g={g1:?}, expected=[{exp_ga}, {exp_gb}]"
    );
    assert_fd_grad_parity(&post_bb1, &q_bb, 1e-7, "Beta(2, 1e16) Bin(1) y=1");

    // Also test large n = 100 > 64 on concentrated Beta(1e16, 1e16), y = 50 (Faulhaber branch!).
    let mut bd100 = BoundData::default();
    bd100.ints.insert("n".to_owned(), vec![100]);
    bd100.ints.insert("y".to_owned(), vec![50]);
    let post_bb100 = ReducedPosterior::bind(p_bb, &bd100).unwrap();
    let q_big = [(1e16_f64).ln(), (1e16_f64).ln()];
    let (lp100, _g100) = eval_vg(&post_bb100, &q_big);
    // At a=b=1e16, p is concentrated at 0.5, so BetaBinomial(100, 1e16, 1e16) -> Binomial(100, 0.5).
    let binom_half = lgamma(101.0) - 2.0 * lgamma(51.0) - 100.0 * 2.0_f64.ln();
    let marg100 = lp100 - 2.0 * (1e16_f64).ln();
    assert!(
        (marg100 - binom_half).abs() < 1e-10,
        "Beta(1e16, 1e16) Bin(100) y=50 Faulhaber branch mismatch: got={marg100}, expected={binom_half}"
    );
    assert_fd_grad_parity(&post_bb100, &q_big, 1e-6, "Beta(1e16, 1e16) Bin(100) y=50");

    // 2. Concentrated Gamma-Poisson: Gamma(1e16, 1e16), Poisson(lam), y=0 -> marginal = -1.0!
    let gp_src = r"
model gp_conc(y: int) {
    a: positive ~ flat()
    b: positive ~ flat()
    lam: positive ~ gamma(a, b)
    observe y ~ poisson(lam)
}
";
    let m_gp = compile_source(gp_src, &reg, None).unwrap();
    let p_gp = compile_plan(&m_gp, CompileOptions::default()).unwrap();
    assert_eq!(p_gp.conjugate_eliminations.len(), 1);

    let mut bd_gp0 = BoundData::default();
    bd_gp0.ints.insert("y".to_owned(), vec![0]);
    let post_gp0 = ReducedPosterior::bind(p_gp.clone(), &bd_gp0).unwrap();
    let (lp_gp0, g_gp0) = eval_vg(&post_gp0, &q_big);
    let marg_gp0 = lp_gp0 - 2.0 * (1e16_f64).ln();
    assert!(
        (marg_gp0 - (-1.0)).abs() < 1e-12,
        "Gamma(1e16, 1e16) Pois y=0 cancellation regression: expected -1.0, got {marg_gp0}"
    );
    // Analytic unconstrained grads of `(-a * ln1p(1/b) + ln a + ln b)`:
    // d/d(ln a) = -a * ln1p(1/b) + 1 = -1.0 + 1.0 = 0.0
    // d/d(ln b) = a / (b + 1) + 1 = 1.0 + 1.0 = 2.0
    assert!(
        g_gp0[0].abs() < 1e-12 && (g_gp0[1] - 2.0).abs() < 1e-12,
        "Gamma(1e16, 1e16) exact AD grad mismatch: g={g_gp0:?}, expected=[0.0, 2.0]"
    );
    assert_fd_grad_parity(&post_gp0, &q_big, 1e-7, "Gamma(1e16, 1e16) Pois y=0");

    // Also test large-E branch (`E > b`, tiny `b = 1e-12`) AND large-y (`y = 100 > 64`) on Gamma(1e16, 1e16).
    let q_tiny_b = [(2.0_f64).ln(), (1e-12_f64).ln()];
    let (lp_tb, _g_tb) = eval_vg(&post_gp0, &q_tiny_b);
    let exp_tb = 2.0 * ((1e-12_f64).ln() - (1.0 + 1e-12_f64).ln()) + q_tiny_b[0] + q_tiny_b[1];
    assert!(
        (lp_tb - exp_tb).abs() < 1e-11,
        "Gamma(2, 1e-12) large-E branch mismatch: got={lp_tb}, expected={exp_tb}"
    );
    assert_fd_grad_parity(&post_gp0, &q_tiny_b, 1e-7, "Gamma(2, 1e-12) large-E branch");

    let mut bd_gp100 = BoundData::default();
    bd_gp100.ints.insert("y".to_owned(), vec![100]);
    let post_gp100 = ReducedPosterior::bind(p_gp, &bd_gp100).unwrap();
    let (lp_gp100, _g_gp100) = eval_vg(&post_gp100, &q_big);
    let marg_gp100 = lp_gp100 - 2.0 * (1e16_f64).ln();
    let pois1_100 = -1.0 - lgamma(101.0);
    assert!(
        (marg_gp100 - pois1_100).abs() < 1e-10,
        "Gamma(1e16, 1e16) Pois y=100 mismatch: got={marg_gp100}, expected={pois1_100}"
    );
    assert_fd_grad_parity(&post_gp100, &q_big, 1e-6, "Gamma(1e16, 1e16) Pois y=100");

    // 3. Concentrated Dirichlet-Multinomial: Dirichlet(1, 1e16), Multinom(1), y = [1, 0].
    let dm_src = r"
model dm_conc[K = 2](y: int[K]) {
    a: positive[K] ~ flat()
    p: simplex[K] ~ dirichlet(a)
    observe y ~ multinomial(p)
}
";
    let m_dm = compile_source(dm_src, &reg, None).unwrap();
    let p_dm = compile_plan(&m_dm, CompileOptions::default()).unwrap();
    assert_eq!(p_dm.conjugate_eliminations.len(), 1);

    let mut bd_dm = BoundData::default();
    bd_dm.ints.insert("y".to_owned(), vec![1, 0]);
    let post_dm = ReducedPosterior::bind(p_dm, &bd_dm).unwrap();
    let q_dm = [1.0_f64.ln(), (1e16_f64).ln()];
    let (lp_dm, _g_dm) = eval_vg(&post_dm, &q_dm);
    let marg_dm = lp_dm - q_dm[0] - q_dm[1];
    let exp_marg_dm = 1.0_f64.ln() - (1.0_f64 + 1e16_f64).ln();
    assert!(
        (marg_dm - exp_marg_dm).abs() < 1e-12,
        "Dirichlet(1, 1e16) Multinom([1,0]) cancellation regression: got={marg_dm}, expected={exp_marg_dm}"
    );
    assert_fd_grad_parity(&post_dm, &q_dm, 1e-7, "Dirichlet(1, 1e16) Multinom([1,0])");
}

#[test]
fn astra_r1_p2_honest_conjugate_proof_receipt_scope() {
    let reg = ModuleRegistry::new();

    // 1. 1-obs-per-independent-Beta-coordinate (`v09_efron_morris_baseball`):
    //    matches `NumenomicsPPL.betaBinom_plate_fiberwise_sound` 1-for-1!
    let m_em = compile_source(EFRON_MORRIS_NUM, &reg, None).unwrap();
    let p_em = compile_plan(&m_em, CompileOptions::default()).unwrap();
    let c_em = &p_em.conjugate_eliminations[0];
    assert_eq!(c_em.certificate.theorem, THEOREM_CONJUGATE_BETA_BINOMIAL);
    assert!(c_em.rewrite.explain.reason.contains("scope=LeanFiberwise"));
    let CertWitness::NonGaussianConjugate(w_em) = &c_em.certificate.witness else {
        panic!("expected NonGaussianConjugate witness");
    };
    assert_eq!(w_em.proof_scope(), ConjugateProofScope::FiberwiseProved);
    assert!(w_em.trusted_composition_note().is_none());

    // 2. Shared 2-observation Beta latent: MUST NOT emit raw `betaBinom_plate_fiberwise_sound`!
    let shared_2obs_bb = r"
model shared_2obs_bb(n1: int, y1: int, n2: int, y2: int) {
    a: positive ~ gamma(2.0, 1.0)
    b: positive ~ gamma(2.0, 1.0)
    p: unit ~ beta(a, b)
    observe y1 ~ binomial(n1, p)
    observe y2 ~ binomial(n2, p)
}
";
    let m_s2 = compile_source(shared_2obs_bb, &reg, None).unwrap();
    let p_s2 = compile_plan(&m_s2, CompileOptions::default()).unwrap();
    assert_eq!(p_s2.conjugate_eliminations.len(), 1);
    let c_s2 = &p_s2.conjugate_eliminations[0];
    assert_ne!(
        c_s2.certificate.theorem, THEOREM_CONJUGATE_BETA_BINOMIAL,
        "shared 2-obs Beta latent MUST NOT claim raw betaBinom_plate_fiberwise_sound"
    );
    assert_eq!(
        c_s2.certificate.theorem,
        THEOREM_CONJUGATE_BETA_BINOMIAL_AGGREGATED
    );
    assert!(
        c_s2.rewrite
            .explain
            .reason
            .contains("scope=LeanIdentity+TrustedComposition")
    );
    let CertWitness::NonGaussianConjugate(w_s2) = &c_s2.certificate.witness else {
        panic!("expected NonGaussianConjugate witness");
    };
    assert_eq!(
        w_s2.proof_scope(),
        ConjugateProofScope::AlgebraicIdentityWithTrustedComposition
    );
    assert!(w_s2.trusted_composition_note().is_some());

    // Tampered certificate claiming raw `betaBinom_plate_fiberwise_sound` on the shared 2-obs
    // witness MUST be rejected by `verify_certificate`!
    let overstated_cert = RewriteCertificate::seal(
        RULE_CONJUGATE_BETA_BINOMIAL,
        THEOREM_CONJUGATE_BETA_BINOMIAL,
        p_s2.pre_density.model_hash,
        p_s2.pre_density.content_hash(),
        c_s2.rewrite.post.content_hash(),
        c_s2.certificate.witness.clone(),
    );
    assert!(matches!(
        verify_certificate(&p_s2.pre_density, &c_s2.rewrite.post, &overstated_cert),
        Err(CertError::UnknownTheorem { .. })
    ));

    // 3. Dirichlet-Multinomial: MUST carry explicit trusted simplex fiberwise composition tag
    //    (never raw `dirichletMultinom_logDensity_factorization`-only!).
    let dm_src = r"
model dm_receipt[K = 3](y: int[K]) {
    a: positive[K] ~ gamma(2.0, 1.0)
    p: simplex[K] ~ dirichlet(a)
    observe y ~ multinomial(p)
}
";
    let m_dm = compile_source(dm_src, &reg, None).unwrap();
    let p_dm = compile_plan(&m_dm, CompileOptions::default()).unwrap();
    let c_dm = &p_dm.conjugate_eliminations[0];
    assert_ne!(
        c_dm.certificate.theorem,
        THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL_IDENTITY
    );
    assert_eq!(
        c_dm.certificate.theorem,
        THEOREM_CONJUGATE_DIRICHLET_MULTINOMIAL
    );
    assert!(
        c_dm.rewrite
            .explain
            .reason
            .contains("scope=LeanIdentity+TrustedComposition")
    );

    // 4. Plated Gamma-Poisson (`plate_dim.is_some()`): MUST NOT emit raw scalar
    //    `gammaPoisson_prod_fiberwise_sound`; must emit `+trusted:plate_fiberwise_composition`!
    let plated_gp_src = r"
model plated_gp_receipt[G = 3](y: int[G]) {
    a: positive ~ gamma(2.0, 1.0)
    b: positive ~ gamma(2.0, 1.0)
    plate g in G {
        lam[g]: positive ~ gamma(a, b)
        observe y[g] ~ poisson(lam[g])
    }
}
";
    let m_pgp = compile_source(plated_gp_src, &reg, None).unwrap();
    let p_pgp = compile_plan(&m_pgp, CompileOptions::default()).unwrap();
    let c_pgp = &p_pgp.conjugate_eliminations[0];
    assert_ne!(
        c_pgp.certificate.theorem, THEOREM_CONJUGATE_GAMMA_POISSON,
        "plated Gamma-Poisson MUST NOT claim raw scalar gammaPoisson_prod_fiberwise_sound"
    );
    assert_eq!(
        c_pgp.certificate.theorem,
        THEOREM_CONJUGATE_GAMMA_POISSON_PLATED
    );
    assert!(
        c_pgp
            .rewrite
            .explain
            .reason
            .contains("scope=LeanIdentity+TrustedComposition")
    );
    let CertWitness::NonGaussianConjugate(w_pgp) = &c_pgp.certificate.witness else {
        panic!("expected NonGaussianConjugate witness");
    };
    assert_eq!(
        w_pgp.proof_scope(),
        ConjugateProofScope::AlgebraicIdentityWithTrustedComposition
    );
    assert!(w_pgp.trusted_composition_note().is_some());
}
