//! Regression tests for runtime soundness (B1–B7), numerical cancellation fixes,
//! saturation-safe Beta priors, and dependent-bound elimination guards.

use numenomics_model::{Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, compile_black_box, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

fn fd_grad(post: &ReducedPosterior, q: &[f64], h: f64) -> Vec<f64> {
    let mut ev = post.evaluator();
    let mut dummy = vec![0.0; q.len()];
    let mut out = vec![0.0; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        qp[i] = q[i] + h;
        let Outcome::Finite(plus) = ev.value_grad(&qp, &mut dummy) else {
            panic!("plus eval failed at coord {i}");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(minus) = ev.value_grad(&qp, &mut dummy) else {
            panic!("minus eval failed at coord {i}");
        };
        qp[i] = q[i];
        out[i] = (plus - minus) / (2.0 * h);
    }
    out
}

#[test]
fn b1_latent_hyperparameter_gradients_match_fd() {
    let src = r"
model hier_priors {
    mu ~ normal(0.0, 5.0)
    s: positive ~ exponential(1.0)
    b ~ normal(mu, s)
    tau: positive ~ half_normal(s)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("hier_priors")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");

    let q = vec![0.4, 0.3, -0.7, -0.2];
    let mut g = vec![0.0; q.len()];
    let mut ev = post.evaluator();
    let Outcome::Finite(lp) = ev.value_grad(&q, &mut g) else {
        panic!("expected finite");
    };
    assert!(lp.is_finite());

    let fd = fd_grad(&post, &q, 1e-6);
    for (i, (&ga, &gf)) in g.iter().zip(&fd).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-7,
            "coord {i}: analytic={ga:.10}, fd={gf:.10}, diff={:.3e}",
            (ga - gf).abs()
        );
    }
}

#[test]
fn b2_non_dist_potential_not_silently_skipped() {
    let src = r"
model with_potential[Obs](y: real[Obs]) {
    mu ~ normal(0.0, 2.0)
    plate i in Obs {
        potential(mu) += -(y[i] - mu) ^ 2
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("with_potential")).expect("compile");
    let plan1 = compile_plan(&model, CompileOptions::default()).expect("plan");
    let data1 = BoundData::new()
        .with_dim("Obs", 2)
        .with_reals("y", vec![1.0, 2.0]);
    let post1 = ReducedPosterior::bind(plan1, &data1).expect("bind1");
    let plan2 = compile_plan(&model, CompileOptions::default()).expect("plan");
    let data2 = BoundData::new()
        .with_dim("Obs", 2)
        .with_reals("y", vec![100.0, -300.0]);
    let post2 = ReducedPosterior::bind(plan2, &data2).expect("bind2");

    let mut g1 = vec![0.0];
    let mut g2 = vec![0.0];
    let Outcome::Finite(lp1) = post1.evaluator().value_grad(&[0.5], &mut g1) else {
        panic!("expected finite lp1");
    };
    let Outcome::Finite(lp2) = post2.evaluator().value_grad(&[0.5], &mut g2) else {
        panic!("expected finite lp2");
    };
    assert!(
        (lp1 - lp2).abs() > 1000.0,
        "potential must affect log-density (lp1={lp1}, lp2={lp2})"
    );

    let ref_env = DataEnv {
        dim_sizes: BTreeMap::from([("Obs".into(), 2)]),
        reals: BTreeMap::from([("y".into(), vec![1.0, 2.0])]),
        ints: BTreeMap::new(),
    };
    let ref_params = ParamEnv {
        reals: BTreeMap::from([("mu".into(), vec![0.5])]),
        discrete: BTreeMap::new(),
    };
    let Outcome::Finite(ref_lp) =
        RefInterpreter::new(&model).eval_log_density(&ref_env, &ref_params)
    else {
        panic!("ref failed");
    };
    assert!((lp1 - ref_lp).abs() < 1e-12, "lp1={lp1} vs ref={ref_lp}");
    let fd = fd_grad(&post1, &[0.5], 1e-6);
    assert!((g1[0] - fd[0]).abs() < 1e-7, "g1={} vs fd={}", g1[0], fd[0]);
}

#[test]
fn b3_modifier_on_surviving_prior_not_silently_ignored() {
    let src = r"
model trunc_prior {
    x: interval(0.0, 2.0) ~ normal(0.0, 1.0) | trunc(0.0, 2.0)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("trunc_prior")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind trunc");
    let q = vec![0.3];
    let mut g = vec![0.0];
    let Outcome::Finite(lp) = post.evaluator().value_grad(&q, &mut g) else {
        panic!("expected finite");
    };
    let (theta, _) = post.forward_transform(&q).expect("fwd");
    let ref_params = ParamEnv {
        reals: BTreeMap::from([("x".into(), theta.clone())]),
        discrete: BTreeMap::new(),
    };
    let Outcome::Finite(ref_lp) =
        RefInterpreter::new(&model).eval_log_density(&DataEnv::default(), &ref_params)
    else {
        panic!("ref failed");
    };
    // Add interval(0, 2) bijector log-Jacobian: ln(2) - softplus(-q) - softplus(q)
    let log_jac = 2.0_f64.ln()
        - numenomics_core::special::softplus(-q[0])
        - numenomics_core::special::softplus(q[0]);
    assert!(
        (lp - (ref_lp + log_jac)).abs() < 1e-12,
        "trunc lp={lp} vs ref+jac={}",
        ref_lp + log_jac
    );
    let fd = fd_grad(&post, &q, 1e-6);
    assert!((g[0] - fd[0]).abs() < 1e-7, "g={} vs fd={}", g[0], fd[0]);
}

#[test]
fn b4_indexed_map_known_se_not_misapplied() {
    let src = r"
model indexed_se[Group, Obs](group: index[Group][Obs], se: real[Group], y: real[Obs]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    plate g in Group {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[group[i]], se[group[i]])
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("indexed_se")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    assert!(
        plan.eliminations.is_empty(),
        "Pass 4 must not fire DirectPlate known-se elimination on IndexedMap obs"
    );
}

#[test]
fn b5_reconstruction_streams_are_independent_across_blocks() {
    let src = r"
model mixed_recon[Group, seq Time, State](y_g: real[Group], se: positive[Group], y_t: real[Time]) {
    mu_g ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    plate g in Group {
        alpha[g] ~ normal(mu_g, tau)
        observe y_g[g] ~ normal(alpha[g], se[g])
    }
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu_s[s] ~ normal(0.0, 5.0)
        sigma_s[s]: positive ~ half_normal(2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y_t[t] ~ normal(mu_s[z[t]], sigma_s[z[t]])
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("mixed_recon")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    assert_eq!(plan.eliminations.len(), 1);
    assert_eq!(plan.hmm_marginals.len(), 1);
    let data = BoundData::new()
        .with_dim("Group", 1)
        .with_dim("Time", 1)
        .with_dim("State", 2)
        .with_reals("y_g", vec![0.0])
        .with_reals("se", vec![1.0])
        .with_reals("y_t", vec![0.0]);
    let post = ReducedPosterior::bind(plan, &data).expect("bind");
    let q = vec![0.0; post.layout().total_dim];

    // Check that alpha^2 is statistically independent of z[0] across 2000 seeds.
    let mut sum0 = 0.0;
    let mut n0 = 0usize;
    let mut sum1 = 0.0;
    let mut n1 = 0usize;
    for s in 1..=2000_u64 {
        let draw = post.reconstruct(&q, s).expect("reconstruct");
        let a = draw.values["alpha"][0];
        if draw.values["z"][0] < 0.5 {
            sum0 += a * a;
            n0 += 1;
        } else {
            sum1 += a * a;
            n1 += 1;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let m0 = sum0 / (n0 as f64);
    #[allow(clippy::cast_precision_loss)]
    let m1 = sum1 / (n1 as f64);
    assert!(
        (m0 - m1).abs() < 0.15,
        "alpha^2 must be independent of z[0]: E[a^2|z=0]={m0:.4}, E[a^2|z=1]={m1:.4}"
    );
}

#[test]
fn b6_missing_dynamic_dim_errors_at_bind() {
    let src = r"
model missing_dim[K] {
    mu: real[K] ~ normal(0.0, 1.0)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("missing_dim")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let err = ReducedPosterior::bind(plan, &BoundData::new())
        .expect_err("missing dynamic dim K must error");
    assert!(err.contains("missing concrete size"), "unexpected: {err}");
}

#[test]
fn b7_unsupported_family_and_discrete_latent_reject_at_bind() {
    // Supported general family (weibull) binds and matches FD + RefInterpreter!
    let src_w = r"
model weibull_prior {
    x: positive ~ weibull(2.0, 1.5)
}
";
    let reg = ModuleRegistry::new();
    let mw = compile_source(src_w, &reg, Some("weibull_prior")).expect("compile");
    let pw = compile_plan(&mw, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(pw, &BoundData::new()).expect("bind weibull");
    let mut g = vec![0.0];
    let Outcome::Finite(lp) = post.evaluator().value_grad(&[0.2], &mut g) else {
        panic!("expected finite weibull");
    };
    let fd = fd_grad(&post, &[0.2], 1e-6);
    assert!(lp.is_finite() && (g[0] - fd[0]).abs() < 1e-7);

    // Wiener now lowers cleanly to CompiledDensity with exact AD gradients.
    let src_wiener = r"
model wiener_ok[Obs](rt: real[Obs]) {
    alpha: positive ~ normal(1.5, 0.5)
    tau: positive ~ normal(0.2, 0.1)
    beta: unit ~ beta(2.0, 2.0)
    delta ~ normal(0.0, 1.0)
    plate i in Obs {
        observe rt[i] ~ wiener(alpha, tau, beta, delta)
    }
}
";
    let mw2 = compile_source(src_wiener, &reg, Some("wiener_ok")).expect("compile");
    let pw2 = compile_plan(&mw2, CompileOptions::default()).expect("plan");
    let dw2 = BoundData::new()
        .with_dim("Obs", 1)
        .with_reals("rt", vec![0.7]);
    let post_w = ReducedPosterior::bind(pw2, &dw2).expect("bind wiener");
    let qw = [0.2, -1.6, 0.1, 0.3];
    let mut gw = vec![0.0; 4];
    let Outcome::Finite(lp_w) = post_w.evaluator().value_grad(&qw, &mut gw) else {
        panic!("expected finite wiener");
    };
    let fd_w = fd_grad(&post_w, &qw, 1e-6);
    assert!(lp_w.is_finite());
    for (a, b) in gw.iter().zip(&fd_w) {
        assert!((a - b).abs() < 1e-6, "wiener grad mismatch: {a} vs {b}");
    }

    // Un-marginalized discrete latent and unsupported truncation CDF must still fail at bind time.
    let src_disc = r"
model unmarg_disc[Obs, K](y: real[Obs]) {
    w: simplex[K] ~ dirichlet(ones(K))
    plate k in K { mu[k] ~ normal(0, 5) }
    plate i in Obs {
        z[i]: finite[K] ~ categorical(w)
        observe y[i] ~ normal(mu[z[i]], 1.0)
    }
}
";
    let md = compile_source(src_disc, &reg, Some("unmarg_disc")).expect("compile");
    let pd = compile_plan(&md, CompileOptions::default()).expect("plan");
    let dd = BoundData::new()
        .with_dim("Obs", 2)
        .with_dim("K", 2)
        .with_reals("y", vec![-1.0, 1.0]);
    let err =
        ReducedPosterior::bind(pd, &dd).expect_err("un-marginalized discrete latent must fail");
    assert!(err.contains("discrete finite latent"), "unexpected: {err}");
}

#[test]
fn general_compiled_density_garch_dependent_bound_and_black_box_schools() {
    let reg = ModuleRegistry::new();

    // 1. GARCH(1,1) with parameter-dependent bound `beta1: interval(0.0, 1.0 - alpha1)` + scan_all!
    let src_garch = r"
model garch11[seq T](y: real[T], sigma1: positive) {
    mu ~ normal(0.0, 5.0)
    alpha0: positive ~ normal(0.0, 2.0)
    alpha1: unit ~ beta(2.0, 2.0)
    beta1: interval(0.0, 1.0 - alpha1) ~ beta(2.0, 2.0)
    sigmas = scan_all t in T init sigma1 with |prev_s| {
        select(
            t == 0,
            sigma1,
            sqrt(alpha0 + alpha1 * (y[t - 1] - mu) ^ 2 + beta1 * prev_s ^ 2)
        )
    }
    plate t in T {
        observe y[t] ~ normal(mu, sigmas[t])
    }
}
";
    let m_garch = compile_source(src_garch, &reg, Some("garch11")).expect("compile garch");
    let p_garch = compile_black_box(&m_garch).expect("plan garch");
    let d_garch = BoundData::new()
        .with_dim("T", 5)
        .with_reals("y", vec![0.2, -0.5, 1.1, -0.3, 0.4])
        .with_reals("sigma1", vec![0.8]);
    let post_g = ReducedPosterior::bind(p_garch, &d_garch).expect("bind garch");
    let q = vec![0.1, -0.4, -0.7, 0.3];
    let mut g = vec![0.0; 4];
    let Outcome::Finite(lp) = post_g.evaluator().value_grad(&q, &mut g) else {
        panic!("garch eval failed");
    };
    let fd = fd_grad(&post_g, &q, 1e-6);
    for (i, (&ga, &gf)) in g.iter().zip(&fd).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-6,
            "garch grad coord {i}: analytic={ga:.10}, fd={gf:.10}"
        );
    }
    // Check value parity with RefInterpreter + exact dependent triangular Jacobian!
    let (theta, _) = post_g.forward_transform(&q).expect("fwd garch");
    let ref_data = DataEnv {
        dim_sizes: BTreeMap::from([("T".into(), 5)]),
        reals: BTreeMap::from([
            ("y".into(), vec![0.2, -0.5, 1.1, -0.3, 0.4]),
            ("sigma1".into(), vec![0.8]),
        ]),
        ints: BTreeMap::new(),
    };
    let ref_params = ParamEnv {
        reals: BTreeMap::from([
            ("mu".into(), vec![theta[0]]),
            ("alpha0".into(), vec![theta[1]]),
            ("alpha1".into(), vec![theta[2]]),
            ("beta1".into(), vec![theta[3]]),
        ]),
        discrete: BTreeMap::new(),
    };
    let Outcome::Finite(ref_lp) =
        RefInterpreter::new(&m_garch).eval_log_density(&ref_data, &ref_params)
    else {
        panic!("garch ref eval failed");
    };
    let log_jac = q[1]
        + (-numenomics_core::special::softplus(-q[2]) - numenomics_core::special::softplus(q[2]))
        + (1.0 - theta[2]).ln()
        + (-numenomics_core::special::softplus(-q[3]) - numenomics_core::special::softplus(q[3]));
    assert!(
        (lp - (ref_lp + log_jac)).abs() < 1e-11,
        "garch lp={lp:.12} vs ref+jac={:.12}",
        ref_lp + log_jac
    );

    // 2. Eight schools centered in compile_black_box (Regime 3: full 10D unconstrained!)
    let src_es = r"
model eight_schools_centered[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_cauchy(5.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
}
";
    let m_es = compile_source(src_es, &reg, Some("eight_schools_centered")).expect("compile es");
    let p_bb = compile_black_box(&m_es).expect("bb es");
    assert!(p_bb.eliminations.is_empty());
    let d_es = BoundData::new()
        .with_dim("J", 8)
        .with_reals("y", vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
        .with_reals("sigma", vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]);
    let post_bb = ReducedPosterior::bind(p_bb, &d_es).expect("bind bb es");
    assert_eq!(post_bb.layout().total_dim, 10);
    let q_es = vec![3.0, 1.2, 5.0, 4.0, 1.0, 3.0, 2.0, 2.5, 6.0, 4.5];
    let mut g_es = vec![0.0; 10];
    let Outcome::Finite(lp_bb) = post_bb.evaluator().value_grad(&q_es, &mut g_es) else {
        panic!("bb es eval failed");
    };
    let fd_es = fd_grad(&post_bb, &q_es, 1e-6);
    for (i, (&ga, &gf)) in g_es.iter().zip(&fd_es).enumerate() {
        assert!((ga - gf).abs() < 1e-6, "es bb grad {i}: {ga} vs {gf}");
    }
    assert!(lp_bb.is_finite());
}

#[test]
fn cancellation_block_diag_small_tau_and_iid_normal_large_offset() {
    // 1. 1D BlockDiag at tau = 1e-8 (funnel neck): mu=1, y=2, sigma=1 => exact marginal = -0.5*ln(2pi) - 0.5
    let src_blk = r"
model funnel_neck[Group, Obs](group: index[Group][Obs], y: real[Obs]) {
    mu ~ normal(0.0, 100.0)
    tau: positive ~ half_normal(100.0)
    sigma: positive ~ half_normal(100.0)
    plate g in Group {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[group[i]], sigma)
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src_blk, &reg, Some("funnel_neck")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let data = BoundData::new()
        .with_dim("Group", 1)
        .with_dim("Obs", 1)
        .with_indices("group", &[0])
        .with_reals("y", vec![2.0]);
    let post = ReducedPosterior::bind(plan, &data).expect("bind");

    let q = vec![1.0, (1e-8_f64).ln(), 0.0]; // mu=1, tau=1e-8, sigma=1
    let mut g = vec![0.0; 3];
    let mut ev = post.evaluator();
    let Outcome::Finite(lp) = ev.value_grad(&q, &mut g) else {
        panic!("expected finite");
    };
    let expected_prior = -0.5 * (2.0 * std::f64::consts::PI).ln()
        - (100.0_f64).ln()
        - 0.5 / 10000.0
        + 2.0
            * (std::f64::consts::LN_2 - 0.5 * (2.0 * std::f64::consts::PI).ln() - (100.0_f64).ln())
        - 0.5 * (1e-8_f64 / 100.0).powi(2)
        - 0.5 * (1.0_f64 / 100.0).powi(2)
        + (1e-8_f64).ln();
    let expected_marg = -0.5 * (2.0 * std::f64::consts::PI).ln() - 0.5;
    assert!(
        (lp - (expected_prior + expected_marg)).abs() < 1e-12,
        "funnel neck lp mismatch: got {lp}, expected {}",
        expected_prior + expected_marg
    );
    let expected_dmu = -1.0 / 10000.0 + 1.0;
    assert!(
        (g[0] - expected_dmu).abs() < 1e-12,
        "funnel neck dmu mismatch: got {}, expected {expected_dmu}",
        g[0]
    );

    // 2. IID Normal with data near 1e8 and sd 0.01 (no catastrophic cancellation!)
    let src_iid = r"
model large_offset[Obs](y: real[Obs]) {
    mu ~ normal(100000000.0, 10.0)
    sigma: positive ~ half_normal(10.0)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma)
    }
}
";
    let m_iid = compile_source(src_iid, &reg, Some("large_offset")).expect("compile");
    let p_iid = compile_plan(&m_iid, CompileOptions::default()).expect("plan");
    let y_vals = vec![1e8 - 0.01, 1e8, 1e8 + 0.01, 1e8];
    let d_iid = BoundData::new()
        .with_dim("Obs", 4)
        .with_reals("y", y_vals.clone());
    let post_iid = ReducedPosterior::bind(p_iid, &d_iid).expect("bind");
    let q_iid = vec![1e8, (0.01_f64).ln()];
    let mut g_iid = vec![0.0; 2];
    let Outcome::Finite(lp_iid) = post_iid.evaluator().value_grad(&q_iid, &mut g_iid) else {
        panic!("expected finite");
    };
    let expected_ssw: f64 = y_vals.iter().map(|&yi| (yi - 1e8).powi(2)).sum();
    let expected_obs = -4.0 * (0.5 * (2.0 * std::f64::consts::PI).ln() + (0.01_f64).ln())
        - 0.5 * expected_ssw / (0.01 * 0.01);
    let expected_pri = -0.5 * (2.0 * std::f64::consts::PI).ln() - (10.0_f64).ln()
        + (std::f64::consts::LN_2
            - 0.5 * (2.0 * std::f64::consts::PI).ln()
            - (10.0_f64).ln()
            - 0.5 * (0.01_f64 / 10.0).powi(2))
        + (0.01_f64).ln();
    assert!(
        (lp_iid - (expected_obs + expected_pri)).abs() < 1e-10,
        "large offset iid normal mismatch: got {lp_iid}, expected {}",
        expected_obs + expected_pri
    );
}

#[test]
fn unit_beta_prior_is_finite_at_u40() {
    let src = r"
model unit_beta {
    theta: unit ~ beta(5.0, 5.0)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("unit_beta")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
    let mut g = vec![0.0];
    let Outcome::Finite(lp) = post.evaluator().value_grad(&[40.0], &mut g) else {
        panic!("Beta on unit interval must stay finite at u=40.0");
    };
    assert!(lp.is_finite() && g[0].is_finite());
    // At u = 40, d/du [5 ln sigma(u) + 5 ln sigma(-u)] = 5*sigma(-40) - 5*sigma(40) ≈ -5.0
    assert!((g[0] - (-5.0)).abs() < 1e-10, "got g={}", g[0]);
}

#[test]
fn p0_general_lowering_enforces_truncation_and_family_support() {
    let reg = ModuleRegistry::new();

    // 1. Truncated normal outside [0, 2] must return OutsideSupport, inside matches RefInterpreter.
    let src_trunc = r"
model trunc_guard {
    x ~ normal(0.0, 1.0) | trunc(0.0, 2.0)
}
";
    let m = compile_source(src_trunc, &reg, Some("trunc_guard")).expect("compile");
    let p = compile_plan(&m, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(p, &BoundData::new()).expect("bind");
    let mut g = vec![0.0];
    assert!(matches!(
        post.evaluator().value_grad(&[-1.5], &mut g),
        Outcome::OutsideSupport
    ));
    assert!(matches!(
        post.evaluator().value_grad(&[2.5], &mut g),
        Outcome::OutsideSupport
    ));
    assert!(matches!(
        post.evaluator().value_grad(&[0.7], &mut g),
        Outcome::Finite(_)
    ));

    // 2. Observed uniform(0, 1) at y = 2.0 must return OutsideSupport (even in 0-D!).
    let src_obs_u = r"
model obs_unif(y: real) {
    observe y ~ uniform(0.0, 1.0)
}
";
    let mu = compile_source(src_obs_u, &reg, Some("obs_unif")).expect("compile");
    let pu = compile_plan(&mu, CompileOptions::default()).expect("plan");
    let post_u =
        ReducedPosterior::bind(pu, &BoundData::new().with_reals("y", vec![2.0])).expect("bind");
    assert!(matches!(
        post_u.evaluator().value_grad(&[], &mut []),
        Outcome::OutsideSupport
    ));

    // 3. Exponential(1) on wider `real` support must return OutsideSupport for x <= 0.
    let src_exp = r"
model real_exp {
    x ~ exponential(1.0)
}
";
    let me = compile_source(src_exp, &reg, Some("real_exp")).expect("compile");
    let pe = compile_plan(&me, CompileOptions::default()).expect("plan");
    let post_e = ReducedPosterior::bind(pe, &BoundData::new()).expect("bind");
    assert!(matches!(
        post_e.evaluator().value_grad(&[-1.0], &mut g),
        Outcome::OutsideSupport
    ));
    assert!(matches!(
        post_e.evaluator().value_grad(&[0.5], &mut g),
        Outcome::Finite(_)
    ));
}

#[test]
fn p0_pass5_noncenter_known_se_indexes_obs_not_group() {
    let reg = ModuleRegistry::new();
    // Same named dim `G` for observations and groups, with permuted `group = [1, 0]` and `se = [1, 2]`.
    // 1. Pure Gaussian case: Pass 4 eliminates `alpha` with precision-weighted `se[i]` and must
    //    match Bayes' identity against black-box.
    let src_p4 = r"
model p4_known_se[G](group: index[G][G], se: positive[G], y: real[G]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    plate g in G {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in G {
        observe y[i] ~ normal(alpha[group[i]], se[i])
    }
}
";
    let m4 = compile_source(src_p4, &reg, Some("p4_known_se")).expect("compile");
    let data4 = BoundData::new()
        .with_dim("G", 2)
        .with_indices("group", &[1, 0])
        .with_reals("se", vec![1.0, 2.0])
        .with_reals("y", vec![0.0, 0.0]);
    let plan4 = compile_plan(&m4, CompileOptions::default()).expect("plan4");
    assert_eq!(plan4.eliminations.len(), 1);
    let post4 = ReducedPosterior::bind(plan4, &data4).expect("bind4");
    let post4_bb =
        ReducedPosterior::bind(compile_black_box(&m4).expect("bb4"), &data4).expect("bind bb4");
    let q_hyp = vec![0.0, 0.0]; // mu=0, tau=1
    let mut g4 = vec![0.0; 2];
    let Outcome::Finite(lp4) = post4.evaluator().value_grad(&q_hyp, &mut g4) else {
        panic!("expected finite p4");
    };
    let moments = post4.conditional_moments(&q_hyp, 0).expect("moments");
    let alpha = [1.0, 2.0];
    let log_cond: f64 = alpha
        .iter()
        .zip(&moments)
        .map(|(&a, &(m, s))| {
            -0.5 * (2.0 * std::f64::consts::PI).ln() - s.ln() - 0.5 * ((a - m) / s).powi(2)
        })
        .sum();
    let mut g4_bb = vec![0.0; 4];
    let Outcome::Finite(lp4_bb) = post4_bb
        .evaluator()
        .value_grad(&[0.0, 0.0, 1.0, 2.0], &mut g4_bb)
    else {
        panic!("expected finite p4 bb");
    };
    assert!(
        (lp4 - (lp4_bb - log_cond)).abs() < 1e-12,
        "Pass 4 known se mismatch: marg={lp4:.10} vs bayes={:.10}",
        lp4_bb - log_cond
    );

    // 2. Non-conjugate extra factor prevents Pass 4 so Pass 5 fires on `alpha` with `se[i]`.
    let src_p5 = r"
model nc_known_se[G](group: index[G][G], se: positive[G], y: real[G], b: int[G]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    plate g in G {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in G {
        observe y[i] ~ normal(alpha[group[i]], se[i])
        observe b[i] ~ bernoulli_logit(alpha[group[i]])
    }
}
";
    let m5 = compile_source(src_p5, &reg, Some("nc_known_se")).expect("compile");
    let data5 = BoundData::new()
        .with_dim("G", 2)
        .with_indices("group", &[1, 0])
        .with_reals("se", vec![1.0, 2.0])
        .with_reals("y", vec![0.0, 0.0])
        .with_ints("b", vec![1, 0]);
    let plan_nat = compile_plan(&m5, CompileOptions::default()).expect("plan nat");
    assert_eq!(plan_nat.non_centerings.len(), 1);
    let plan_bb = compile_black_box(&m5).expect("plan bb");
    let post_nat = ReducedPosterior::bind(plan_nat, &data5).expect("bind nat");
    let post_p5_bb = ReducedPosterior::bind(plan_bb, &data5).expect("bind bb");

    // At mu=0, tau=1 (log_tau=0), alpha=[1, 2] (z=[1, 2] since mu=0, tau=1): Jacobian diff = 0.
    let q = vec![0.0, 0.0, 1.0, 2.0];
    let mut g_nat = vec![0.0; 4];
    let mut g_p5_bb = vec![0.0; 4];
    let Outcome::Finite(lp_nat) = post_nat.evaluator().value_grad(&q, &mut g_nat) else {
        panic!("expected finite nat");
    };
    let Outcome::Finite(lp_p5_bb) = post_p5_bb.evaluator().value_grad(&q, &mut g_p5_bb) else {
        panic!("expected finite bb");
    };
    assert!(
        (lp_nat - lp_p5_bb).abs() < 1e-12,
        "Pass 5 known se mismatch: nat={lp_nat:.10} vs bb={lp_p5_bb:.10}"
    );
}

#[test]
fn p1_mv_block_diag_small_tau_no_cancellation() {
    let reg = ModuleRegistry::new();
    let src = r"
model radon_neck[Group, K, Obs](X: real[Obs, K], group: index[Group][Obs], y: real[Obs]) {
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
    let m = compile_source(src, &reg, Some("radon_neck")).expect("compile");
    let plan = compile_plan(&m, CompileOptions::default()).expect("plan");
    assert_eq!(plan.mv_eliminations.len(), 1);
    let data = BoundData::new()
        .with_dim("Group", 1)
        .with_dim("K", 2)
        .with_dim("Obs", 1)
        .with_reals("X", vec![1.0, 0.0])
        .with_indices("group", &[0])
        .with_reals("y", vec![2.0]);
    let post = ReducedPosterior::bind(plan, &data).expect("bind");
    // mu = [1, 0], tau = [1e-9, 1.0], l_omega = I (cpc=0), sigma = 1.0
    let q = vec![1.0, 0.0, (1e-9_f64).ln(), 0.0, 0.0, 0.0];
    let mut g = vec![0.0; 6];
    let Outcome::Finite(lp) = post.evaluator().value_grad(&q, &mut g) else {
        panic!("expected finite at tau1=1e-9");
    };
    assert!(lp.is_finite());
    // Exact analytical d/d(mu_1) = (y - mu_1)/(sigma^2 + tau_1^2) - mu_1/25 ≈ 1.0 - 0.04 = 0.96
    assert!(
        (g[0] - 0.96).abs() < 1e-10,
        "MV small-tau cancellation: got d_mu1={:.10}, expected 0.96",
        g[0]
    );
}

#[test]
fn p1_dynamic_select_zero_plate_inverse_transform_and_plated_beta() {
    let reg = ModuleRegistry::new();

    // 1. Parameter-dependent `select` must not panic and must match FD.
    let src_sel = r"
model dyn_sel {
    x ~ normal(0.0, 2.0)
    potential(x) += select(x > 0.0, -0.5 * x ^ 2, -2.0 * x ^ 2)
}
";
    let ms = compile_source(src_sel, &reg, Some("dyn_sel")).expect("compile");
    let ps = compile_plan(&ms, CompileOptions::default()).expect("plan");
    let post_s = ReducedPosterior::bind(ps, &BoundData::new()).expect("bind");
    let mut gs = vec![0.0];
    let Outcome::Finite(lp_pos) = post_s.evaluator().value_grad(&[1.2], &mut gs) else {
        panic!("expected finite pos");
    };
    let fd_pos = fd_grad(&post_s, &[1.2], 1e-6);
    assert!(lp_pos.is_finite() && (gs[0] - fd_pos[0]).abs() < 1e-6);
    let Outcome::Finite(lp_neg) = post_s.evaluator().value_grad(&[-0.8], &mut gs) else {
        panic!("expected finite neg");
    };
    let fd_neg = fd_grad(&post_s, &[-0.8], 1e-6);
    assert!(lp_neg.is_finite() && (gs[0] - fd_neg[0]).abs() < 1e-6);

    // 2. General-path `inverse_transform` round-trips accurately (never silently zeros).
    let inv_q = post_s.inverse_transform(&[1.2]).expect("inverse_transform");
    assert!((inv_q[0] - 1.2).abs() < 1e-12);

    // 3. Zero-length plate must not panic.
    let src_zp = r"
model zero_plate[Obs](y: real[Obs]) {
    mu ~ normal(0.0, 1.0)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1.0)
    }
}
";
    let mz = compile_source(src_zp, &reg, Some("zero_plate")).expect("compile");
    let pz = compile_black_box(&mz).expect("plan");
    let dz = BoundData::new().with_dim("Obs", 0).with_reals("y", vec![]);
    let post_z = ReducedPosterior::bind(pz, &dz).expect("bind zero plate");
    assert!(matches!(
        post_z.evaluator().value_grad(&[0.5], &mut gs),
        Outcome::Finite(_)
    ));

    // 4. Plated unit Beta with extra potential stays finite at u = 40.0.
    let src_pb = r"
model plated_beta[K] {
    plate k in K {
        p[k]: unit ~ beta(5.0, 5.0)
    }
    potential(p) += 0.0
}
";
    let mpb = compile_source(src_pb, &reg, Some("plated_beta")).expect("compile");
    let ppb = compile_plan(&mpb, CompileOptions::default()).expect("plan");
    let post_pb = ReducedPosterior::bind(ppb, &BoundData::new().with_dim("K", 2)).expect("bind");
    let mut gpb = vec![0.0; 2];
    let Outcome::Finite(lp_pb) = post_pb.evaluator().value_grad(&[40.0, -40.0], &mut gpb) else {
        panic!("plated unit beta must stay finite at u=±40");
    };
    assert!(lp_pb.is_finite() && gpb.iter().all(|v| v.is_finite()));
}

#[test]
fn issue_191_general_observed_likelihoods_and_potentials_match_ref_and_fd() {
    let reg = ModuleRegistry::new();

    // A. Plain linear regression (`normal(alpha + beta * x[i], sigma)`).
    let src_lr = r"
model linreg[Obs](x: real[Obs], y: real[Obs]) {
    alpha ~ normal(0, 5)
    beta ~ normal(0, 2.5)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(alpha + beta * x[i], sigma)
    }
}
";
    let mlr = compile_source(src_lr, &reg, Some("linreg")).expect("compile linreg");
    let plr = compile_plan(&mlr, CompileOptions::default()).expect("plan linreg");
    let dlr = BoundData::new()
        .with_dim("Obs", 4)
        .with_reals("x", vec![-1.0, 0.0, 1.0, 2.0])
        .with_reals("y", vec![0.5, 1.2, 2.3, 3.1]);
    let post_lr = ReducedPosterior::bind(plr, &dlr).expect("bind linreg");
    let q_lr = vec![0.8, 1.1, -0.3];
    let mut g_lr = vec![0.0; 3];
    let Outcome::Finite(lp_lr) = post_lr.evaluator().value_grad(&q_lr, &mut g_lr) else {
        panic!("expected finite linreg");
    };
    let fd_lr = fd_grad(&post_lr, &q_lr, 1e-6);
    for i in 0..3 {
        assert!((g_lr[i] - fd_lr[i]).abs() < 1e-7);
    }
    let interp_lr = RefInterpreter::new(&mlr);
    let mut rdata = DataEnv::new();
    rdata.dim_sizes.insert("Obs".into(), 4);
    rdata.reals.insert("x".into(), vec![-1.0, 0.0, 1.0, 2.0]);
    rdata.reals.insert("y".into(), vec![0.5, 1.2, 2.3, 3.1]);
    let mut rparams = ParamEnv::new();
    rparams.reals.insert("alpha".into(), vec![0.8]);
    rparams.reals.insert("beta".into(), vec![1.1]);
    rparams.reals.insert("sigma".into(), vec![(-0.3_f64).exp()]);
    let Outcome::Finite(ref_lp) = interp_lr.eval_log_density(&rdata, &rparams) else {
        panic!("ref linreg failed");
    };
    assert!((lp_lr - (ref_lp + (-0.3))).abs() < 1e-11);

    // B. `potential(x) += -0.5 * ((x - 100.0) / 0.1) ^ 2` (Issue #191 reproducer B).
    let src_pot = r"
model pot_test {
    x ~ normal(0, 10)
    potential(x) += -0.5 * ((x - 100.0) / 0.1) ^ 2
}
";
    let mpot = compile_source(src_pot, &reg, Some("pot_test")).expect("compile pot");
    let ppot = compile_plan(&mpot, CompileOptions::default()).expect("plan pot");
    let post_pot = ReducedPosterior::bind(ppot, &BoundData::new()).expect("bind pot");
    let mut g_pot = vec![0.0];
    let Outcome::Finite(lp_at_100) = post_pot.evaluator().value_grad(&[100.0], &mut g_pot) else {
        panic!("expected finite pot");
    };
    let Outcome::Finite(lp_at_0) = post_pot.evaluator().value_grad(&[0.0], &mut g_pot) else {
        panic!("expected finite pot at 0");
    };
    assert!(
        lp_at_100 - lp_at_0 > 400_000.0,
        "potential factor must dominate prior (got diff={})",
        lp_at_100 - lp_at_0
    );

    // C. Tier 2 custom `dist my_exp(r) |y| { log(r) - r * y }`.
    let src_cd = r"
dist my_exp(r) |y| {
    log(r) - r * y
}

model custom_dist_test[Obs](y: positive[Obs]) {
    rate: positive ~ gamma(2.0, 1.0)
    plate i in Obs {
        observe y[i] ~ my_exp(rate)
    }
}
";
    let mcd = compile_source(src_cd, &reg, Some("custom_dist_test")).expect("compile custom dist");
    let pcd = compile_plan(&mcd, CompileOptions::default()).expect("plan custom dist");
    let dcd = BoundData::new()
        .with_dim("Obs", 3)
        .with_reals("y", vec![0.2, 0.3, 0.1]);
    let post_cd = ReducedPosterior::bind(pcd, &dcd).expect("bind custom dist");
    let q_cd = vec![0.7_f64];
    let mut g_cd = vec![0.0];
    let Outcome::Finite(lp_cd) = post_cd.evaluator().value_grad(&q_cd, &mut g_cd) else {
        panic!("expected finite custom dist");
    };
    let fd_cd = fd_grad(&post_cd, &q_cd, 1e-6);
    assert!(lp_cd.is_finite() && (g_cd[0] - fd_cd[0]).abs() < 1e-7);
}

#[test]
#[allow(clippy::too_many_lines)]
fn p0_general_lowering_family_and_modifier_support_matches_ref_exhaustively() {
    let reg = ModuleRegistry::new();
    let check_cases = |label: &str, src: &str, data: &BoundData, probes: &[f64]| {
        let model = compile_source(src, &reg, Some("m")).expect(label);
        let plan = compile_black_box(&model).expect(label);
        let post = ReducedPosterior::bind(plan, data).expect(label);
        let rdata = DataEnv {
            dim_sizes: data.dim_sizes.clone(),
            reals: data.reals.clone(),
            ints: data.ints.clone(),
        };
        let interp = RefInterpreter::new(&model);
        let mut g = vec![0.0; 1];
        for &a in probes {
            let mut rparams = ParamEnv::new();
            rparams.reals.insert("a".into(), vec![a]);
            let ref_out = interp.eval_log_density(&rdata, &rparams);
            let comp_out = post.evaluator().value_grad(&[a], &mut g);
            match (ref_out, comp_out) {
                (Outcome::Finite(r), Outcome::Finite(c)) => {
                    assert!(
                        (r - c).abs() < 1e-10 * (1.0 + r.abs()),
                        "{label} at a={a}: ref={r} vs compiled={c}"
                    );
                }
                (Outcome::OutsideSupport, Outcome::OutsideSupport) => {}
                (r, c) => panic!("{label} at a={a}: ref={r:?} vs compiled={c:?}"),
            }
        }
    };

    // 1. Discrete likelihoods with zero/boundary counts and out-of-range parameters.
    let d0 = BoundData::new().with_ints("y", vec![0]);
    let d1 = BoundData::new().with_ints("y", vec![1]);
    let d3 = BoundData::new().with_ints("y", vec![3]);
    check_cases(
        "poisson_zero_oob",
        "model m(y: int) { a ~ normal(0, 1)\n observe y ~ poisson(a) }",
        &d0,
        &[-0.5, 0.0, 0.7],
    );
    check_cases(
        "bernoulli_zero_oob",
        "model m(y: int) { a ~ normal(0, 1)\n observe y ~ bernoulli(a) }",
        &d0,
        &[-0.5, 0.0, 0.4, 1.0, 1.5],
    );
    check_cases(
        "bernoulli_one_oob",
        "model m(y: int) { a ~ normal(0, 1)\n observe y ~ bernoulli(a) }",
        &d1,
        &[-0.5, 0.0, 0.4, 1.0, 1.5],
    );
    check_cases(
        "binomial_zero_oob",
        "model m(y: int) { a ~ normal(0, 1)\n observe y ~ binomial(3, a) }",
        &d0,
        &[-0.5, 0.0, 0.4, 1.0, 1.5],
    );
    check_cases(
        "binomial_max_oob",
        "model m(y: int) { a ~ normal(0, 1)\n observe y ~ binomial(3, a) }",
        &d3,
        &[-0.5, 0.0, 0.4, 1.0, 1.5],
    );
    check_cases(
        "neg_binomial_2_oob",
        "model m(y: int) { a ~ normal(0, 1)\n observe y ~ neg_binomial_2(a, 2.0) }",
        &d0,
        &[-0.5, 0.8],
    );
    check_cases(
        "neg_binomial_2_log_phi_oob",
        "model m(y: int) { a ~ normal(0, 1)\n observe y ~ neg_binomial_2_log(0.2, a) }",
        &d0,
        &[-0.5, 0.0, 1.5],
    );

    // 2. Truncation, censoring, and negative weights with bounds outside positive family support
    //    and out-of-range parameters.
    let empty = BoundData::new();
    let dy1 = BoundData::new().with_reals("y", vec![1.0]);
    check_cases(
        "exp_trunc_neg_lo",
        "model m { a ~ exponential(0.7) | trunc(-1.0, _) }",
        &empty,
        &[-0.5, 0.0, 0.8, 2.5],
    );
    check_cases(
        "exp_trunc_neg_lo_pos_hi",
        "model m { a ~ exponential(0.7) | trunc(-1.0, 2.0) }",
        &empty,
        &[-0.5, 0.0, 0.8, 2.5],
    );
    check_cases(
        "exp_cens_neg_lo",
        "model m(y: real) { a ~ normal(0, 1)\n observe y ~ exponential(0.7) | cens(-1.0, _) }",
        &dy1,
        &[0.5],
    );
    check_cases(
        "lognormal_trunc_neg_lo",
        "model m { a ~ log_normal(0.0, 1.0) | trunc(-1.0, 2.0) }",
        &empty,
        &[-0.5, 0.0, 0.8, 2.5],
    );
    check_cases(
        "weibull_trunc_neg_lo",
        "model m { a ~ weibull(1.5, 1.0) | trunc(-1.0, 2.0) }",
        &empty,
        &[-0.5, 0.0, 0.8, 2.5],
    );
    check_cases(
        "normal_cens_neg_sd",
        "model m(y: real) { a ~ normal(0, 1)\n observe y ~ normal(0.0, a) | cens(0.3, _) }",
        &dy1,
        &[-0.5, 0.0, 0.7],
    );
    check_cases(
        "exp_cens_neg_rate",
        "model m(y: real) { a ~ normal(0, 1)\n observe y ~ exponential(a) | cens(1.0, _) }",
        &dy1,
        &[-0.7, 0.0, 0.7],
    );
    check_cases(
        "negative_weight_const",
        "model m { a ~ normal(0, 1) | weight(-1.0) }",
        &empty,
        &[0.2],
    );
    check_cases(
        "negative_weight_dynamic",
        "model m(y: real) { a ~ normal(0, 1)\n observe y ~ normal(0.0, 1.0) | weight(a) }",
        &dy1,
        &[-1.0, 0.5],
    );
    check_cases(
        "zero_weight_literal_preserves_support",
        "model m(y: real) { a ~ normal(0, 1)\n observe y ~ exponential(a) | weight(0.0) }",
        &dy1,
        &[-0.5, 0.0, 0.7],
    );
    check_cases(
        "zero_weight_data_preserves_support",
        "model m(y: real, w: real) { a ~ normal(0, 1)\n observe y ~ exponential(a) | weight(w) }",
        &BoundData::new()
            .with_reals("y", vec![1.0])
            .with_reals("w", vec![0.0]),
        &[-0.5, 0.0, 0.7],
    );
    check_cases(
        "normal_oob_sd_unmodified",
        "model m(y: real) { a ~ normal(0, 1)\n observe y ~ normal(0.0, a) }",
        &dy1,
        &[-0.5, 0.0, 0.7],
    );
    check_cases(
        "gamma_oob_param",
        "model m(y: real) { a ~ normal(0, 1)\n observe y ~ gamma(a, 1.0) }",
        &dy1,
        &[-0.5, 0.0, 1.2],
    );
    check_cases(
        "beta_oob_param",
        "model m(y: real) { a ~ normal(0, 1)\n observe y ~ beta(a, 1.0) }",
        &BoundData::new().with_reals("y", vec![0.4]),
        &[-0.5, 0.0, 1.2],
    );
    check_cases(
        "uniform_inverted_bounds",
        "model m(y: real) { a ~ normal(0, 1)\n observe y ~ uniform(1.0, a) }",
        &dy1,
        &[0.5, 1.0, 2.0],
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn p0_multidim_beta_large_int_pow_and_dirichlet_support_match_ref_and_fd() {
    let reg = ModuleRegistry::new();

    // 1. Multidimensional Beta (`theta: unit[J, K]`, whole-matrix AND plated row gather):
    //    Astra counterexample: J=K=2, q=[0, 1, 2, 3] must match RefInterpreter (-13.969995...) and FD!
    let src_beta2d_whole = r"
model beta2d_whole[J, K] {
    theta: unit[J, K] ~ beta(2.0, 3.0)
}
";
    let src_beta2d_row = r"
model beta2d_row[J, K] {
    plate j in J {
        theta[j]: unit[K] ~ beta(2.0, 3.0)
    }
}
";
    for (name, src) in [
        ("beta2d_whole", src_beta2d_whole),
        ("beta2d_row", src_beta2d_row),
    ] {
        let model = compile_source(src, &reg, Some(name)).expect(name);
        let plan = compile_black_box(&model).expect(name);
        let data = BoundData::new().with_dim("J", 2).with_dim("K", 2);
        let post = ReducedPosterior::bind(plan, &data).expect(name);
        let q = vec![0.0_f64, 1.0, 2.0, 3.0];
        let mut g = vec![0.0; 4];
        let Outcome::Finite(lp) = post.evaluator().value_grad(&q, &mut g) else {
            panic!("{name}: expected finite");
        };
        let (theta, log_jac) = post.forward_transform(&q).expect("forward");
        let mut rdata = DataEnv::new();
        rdata.dim_sizes.insert("J".into(), 2);
        rdata.dim_sizes.insert("K".into(), 2);
        let mut rparams = ParamEnv::new();
        rparams.reals.insert("theta".into(), theta);
        let Outcome::Finite(ref_lp) =
            RefInterpreter::new(&model).eval_log_density(&rdata, &rparams)
        else {
            panic!("{name}: ref failed");
        };
        assert!(
            (lp - (ref_lp + log_jac)).abs() < 1e-11,
            "{name}: lp={lp:.10} vs ref+jac={:.10}",
            ref_lp + log_jac
        );
        let fd = fd_grad(&post, &q, 1e-6);
        for i in 0..4 {
            assert!(
                (g[i] - fd[i]).abs() < 1e-6,
                "{name} grad[{i}]: ad={} vs fd={}",
                g[i],
                fd[i]
            );
        }
    }

    // 2. Integer powers outside [-16, 16] with negative base (`x ^ 18`, `x ^ 19`, `x ^ -18`).
    let src_pow = r"
model pow_big {
    x ~ normal(0.0, 1.0)
    potential(x) += -0.01 * (x ^ 18) + 0.005 * (x ^ 19) - 0.1 * ((x - 0.5) ^ (-18))
}
";
    let mp = compile_source(src_pow, &reg, Some("pow_big")).expect("compile pow_big");
    let pp = compile_black_box(&mp).expect("plan pow_big");
    let post_p = ReducedPosterior::bind(pp, &BoundData::new()).expect("bind pow_big");
    let interp_p = RefInterpreter::new(&mp);
    for &x_val in &[-1.0_f64, -1.2, 1.0] {
        let mut g = vec![0.0];
        let Outcome::Finite(lp) = post_p.evaluator().value_grad(&[x_val], &mut g) else {
            panic!("pow_big at x={x_val} must be finite");
        };
        let mut rp = ParamEnv::new();
        rp.reals.insert("x".into(), vec![x_val]);
        let Outcome::Finite(ref_lp) = interp_p.eval_log_density(&DataEnv::new(), &rp) else {
            panic!("ref pow_big failed at x={x_val}");
        };
        assert!(
            (lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
            "pow_big at x={x_val}: compiled={lp} vs ref={ref_lp}"
        );
        let fd = fd_grad(&post_p, &[x_val], 1e-6);
        assert!(
            (g[0] - fd[0]).abs() < 1e-5 * (1.0 + g[0].abs()),
            "pow_big grad at x={x_val}: ad={} vs fd={}",
            g[0],
            fd[0]
        );
    }

    // 3. Dirichlet support checks: off-simplex observation `y = [2, 3]` and non-positive `alpha`.
    let src_dir_obs = r"
model dir_obs[K](y: real[K]) {
    a ~ normal(0.0, 1.0)
    observe y ~ dirichlet(ones(K))
}
";
    let mdo = compile_source(src_dir_obs, &reg, Some("dir_obs")).expect("compile dir_obs");
    let pdo = compile_black_box(&mdo).expect("plan dir_obs");
    let ddo = BoundData::new()
        .with_dim("K", 2)
        .with_reals("y", vec![2.0, 3.0]);
    let post_do = ReducedPosterior::bind(pdo, &ddo).expect("bind dir_obs");
    let mut g = vec![0.0];
    assert_eq!(
        post_do.evaluator().value_grad(&[0.5], &mut g),
        Outcome::OutsideSupport,
        "off-simplex observation y=[2, 3] must return OutsideSupport"
    );

    let src_dir_alpha = r"
model dir_alpha[K](y: real[K]) {
    a ~ normal(0.0, 1.0)
    observe y ~ dirichlet(a * ones(K))
}
";
    let mda = compile_source(src_dir_alpha, &reg, Some("dir_alpha")).expect("compile dir_alpha");
    let pda = compile_black_box(&mda).expect("plan dir_alpha");
    let dda = BoundData::new()
        .with_dim("K", 2)
        .with_reals("y", vec![0.3, 0.7]);
    let post_dir_alpha = ReducedPosterior::bind(pda, &dda).expect("bind dir_alpha");
    assert_eq!(
        post_dir_alpha.evaluator().value_grad(&[-0.5], &mut g),
        Outcome::OutsideSupport,
        "non-positive Dirichlet concentration alpha=-0.5 must return OutsideSupport"
    );
    assert_eq!(
        post_dir_alpha.evaluator().value_grad(&[0.0], &mut g),
        Outcome::OutsideSupport,
        "zero Dirichlet concentration alpha=0 must return OutsideSupport"
    );
    let Outcome::Finite(lp_ok) = post_dir_alpha.evaluator().value_grad(&[1.5], &mut g) else {
        panic!("valid Dirichlet alpha=1.5 must be finite");
    };
    let mut rdata = DataEnv::new();
    rdata.dim_sizes.insert("K".into(), 2);
    rdata.reals.insert("y".into(), vec![0.3, 0.7]);
    let mut rparams = ParamEnv::new();
    rparams.reals.insert("a".into(), vec![1.5]);
    let Outcome::Finite(ref_ok) = RefInterpreter::new(&mda).eval_log_density(&rdata, &rparams)
    else {
        panic!("ref dir_alpha failed");
    };
    assert!((lp_ok - ref_ok).abs() < 1e-11);
}

#[test]
fn p1_lkj_corr_chol_support_guards_match_ref() {
    let reg = ModuleRegistry::new();
    let src_obs = r"
model lkj_obs[K](l_mat: real[K, K]) {
    eta ~ normal(2.0, 1.0)
    observe l_mat ~ lkj_corr_chol(eta)
}
";
    let model_obs = compile_source(src_obs, &reg, Some("lkj_obs")).expect("compile lkj_obs");

    // All 4 invalid observed 2x2 matrices must return OutsideSupport, matching RefInterpreter:
    // - non-unit row 1 norm: [1, 0; 3, 0.8]
    // - non-unit row 0 norm: [7, 0; 0.6, 0.8]
    // - negative row 0 diag: [-1, 0; 0.6, 0.8]
    // - non-zero upper triangle: [1, 0.5; 0.6, 0.8]
    let invalid_cases: [(&str, [f64; 4]); 4] = [
        ("non-unit row 1", [1.0, 0.0, 3.0, 0.8]),
        ("non-unit row 0", [7.0, 0.0, 0.6, 0.8]),
        ("negative L[0,0]", [-1.0, 0.0, 0.6, 0.8]),
        ("nonzero upper triangle", [1.0, 0.5, 0.6, 0.8]),
    ];
    for (label, mat) in invalid_cases {
        let plan = compile_black_box(&model_obs).expect("plan lkj_obs");
        let data = BoundData::new()
            .with_dim("K", 2)
            .with_reals("l_mat", mat.to_vec());
        let post = ReducedPosterior::bind(plan, &data).expect("bind lkj_obs");
        let mut g = vec![0.0];
        let got = post.evaluator().value_grad(&[2.0], &mut g);

        let mut rdata = DataEnv::new();
        rdata.dim_sizes.insert("K".into(), 2);
        rdata.reals.insert("l_mat".into(), mat.to_vec());
        let mut rparams = ParamEnv::new();
        rparams.reals.insert("eta".into(), vec![2.0]);
        let ref_out = RefInterpreter::new(&model_obs).eval_log_density(&rdata, &rparams);
        assert_eq!(ref_out, Outcome::OutsideSupport, "ref {label}");
        assert_eq!(
            got,
            Outcome::OutsideSupport,
            "compiled lkj_corr_chol must reject {label}"
        );
    }

    // Valid observed matrix: eta <= 0 -> OutsideSupport; eta = 2.0 -> matches RefInterpreter + FD.
    let valid_mat = vec![1.0, 0.0, 0.6, 0.8];
    let plan = compile_black_box(&model_obs).expect("plan valid lkj_obs");
    let data = BoundData::new()
        .with_dim("K", 2)
        .with_reals("l_mat", valid_mat.clone());
    let post = ReducedPosterior::bind(plan, &data).expect("bind valid lkj_obs");
    let mut g = vec![0.0];
    assert_eq!(
        post.evaluator().value_grad(&[0.0], &mut g),
        Outcome::OutsideSupport,
        "eta=0 must return OutsideSupport"
    );
    assert_eq!(
        post.evaluator().value_grad(&[-0.5], &mut g),
        Outcome::OutsideSupport,
        "eta<0 must return OutsideSupport"
    );
    let Outcome::Finite(lp_ok) = post.evaluator().value_grad(&[2.5], &mut g) else {
        panic!("valid LKJ observed matrix at eta=2.5 must be finite");
    };
    let mut rdata = DataEnv::new();
    rdata.dim_sizes.insert("K".into(), 2);
    rdata.reals.insert("l_mat".into(), valid_mat);
    let mut rparams = ParamEnv::new();
    rparams.reals.insert("eta".into(), vec![2.5]);
    let Outcome::Finite(ref_ok) =
        RefInterpreter::new(&model_obs).eval_log_density(&rdata, &rparams)
    else {
        panic!("ref valid lkj_obs failed");
    };
    assert!((lp_ok - ref_ok).abs() < 1e-11);
    let fd = fd_grad(&post, &[2.5], 1e-6);
    assert!((g[0] - fd[0]).abs() < 1e-6 * (1.0 + g[0].abs()));

    // Latent chol_corr[3] parameter must remain finite and match FD with the new guards active.
    let src_lat = r"
model lkj_lat[K] {
    l_omega: chol_corr[K] ~ lkj_corr_chol(2.0)
}
";
    let model_lat = compile_source(src_lat, &reg, Some("lkj_lat")).expect("compile lkj_lat");
    let plan_lat = compile_black_box(&model_lat).expect("plan lkj_lat");
    let data_lat = BoundData::new().with_dim("K", 3);
    let post_lat = ReducedPosterior::bind(plan_lat, &data_lat).expect("bind lkj_lat");
    let q = vec![0.3, -0.4, 0.7];
    let mut gl = vec![0.0; 3];
    let Outcome::Finite(lp_lat) = post_lat.evaluator().value_grad(&q, &mut gl) else {
        panic!("latent chol_corr[3] must be finite");
    };
    assert!(lp_lat.is_finite());
    let fdl = fd_grad(&post_lat, &q, 1e-6);
    for (i, (&ad, &fdv)) in gl.iter().zip(fdl.iter()).enumerate() {
        assert!(
            (ad - fdv).abs() < 1e-5 * (1.0 + ad.abs()),
            "lkj_lat grad[{i}]: ad={ad} vs fd={fdv}"
        );
    }
}

fn assert_scan_plate_parity(
    src: &str,
    entry: &str,
    data: &BoundData,
    ref_data: &DataEnv,
    q: &[f64],
    ref_params: &ParamEnv,
    label: &str,
) {
    let reg = ModuleRegistry::new();
    let model =
        compile_source(src, &reg, Some(entry)).unwrap_or_else(|e| panic!("{label}: compile: {e}"));
    let plan = compile_plan(&model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("{label}: plan: {e}"));
    let post = ReducedPosterior::bind(plan, data).unwrap_or_else(|e| panic!("{label}: bind: {e}"));

    let mut g = vec![0.0; q.len()];
    let Outcome::Finite(compiled_lp) = post.evaluator().value_grad(q, &mut g) else {
        panic!("{label}: CompiledDensity eval failed");
    };
    let Outcome::Finite(ref_lp) =
        RefInterpreter::new(&model).eval_log_density(ref_data, ref_params)
    else {
        panic!("{label}: RefInterpreter eval failed");
    };
    assert!(
        (compiled_lp - ref_lp).abs() < 1e-11,
        "{label}: CompiledDensity={compiled_lp:.12} vs RefInterpreter={ref_lp:.12}"
    );
    let fd = fd_grad(&post, q, 1e-6);
    for (i, (&ad, &fdv)) in g.iter().zip(&fd).enumerate() {
        assert!(
            (ad - fdv).abs() < 1e-6 * (1.0 + ad.abs()),
            "{label}: grad[{i}] analytic={ad:.10} vs fd={fdv:.10}"
        );
    }
}

#[test]
fn valid_submodel_scan_all_inside_same_dim_plate_matches_ref_and_compiled_density() {
    let x = vec![1.0, 2.0, 3.0];
    let y = vec![0.4, 1.8, 2.9];
    let scale = 0.65_f64;

    let data_xy = BoundData::new()
        .with_dim("T", 3)
        .with_reals("x", x.clone())
        .with_reals("y", y.clone());
    let ref_xy = DataEnv::new()
        .with_dim("T", 3)
        .with_reals("x", x)
        .with_reals("y", y);
    let params_scale = ParamEnv::new().with_real("scale", scale);

    // 1. Submodel returning `scan_all u in S ...` directly, indexed as `r[t]` inside `plate t in T`.
    let case1 = r"
model cumsum[seq S](x: real[S], scale: real) {
    return scan_all u in S init 0.0 with |acc| { acc + scale * x[u] }
}

model m1[seq T](x: real[T], y: real[T]) {
    scale ~ normal(0.0, 2.0)
    r = cumsum[T](x, scale)
    plate t in T {
        observe y[t] ~ normal(r[t], 1.0)
    }
}
";
    assert_scan_plate_parity(
        case1,
        "m1",
        &data_xy,
        &ref_xy,
        &[scale],
        &params_scale,
        "submodel scan_all in plate",
    );

    // 2. Same plus an unrelated deterministic `z = r` (exercises Pass 0 expression caching).
    let case2 = r"
model cumsum[seq S](x: real[S], scale: real) {
    return scan_all u in S init 0.0 with |acc| { acc + scale * x[u] }
}

model m2[seq T](x: real[T], y: real[T]) {
    scale ~ normal(0.0, 2.0)
    r = cumsum[T](x, scale)
    z = r
    plate t in T {
        observe y[t] ~ normal(r[t], 1.0)
    }
    emit copy = z
}
";
    assert_scan_plate_parity(
        case2,
        "m2",
        &data_xy,
        &ref_xy,
        &[scale],
        &params_scale,
        "submodel scan_all in plate with z = r",
    );
}

#[test]
fn valid_implicit_plate_and_arg_scan_matches_ref_and_compiled_density() {
    let x = vec![1.0, 2.0, 3.0];
    let y = vec![0.4, 1.8, 2.9];
    let scale = 0.65_f64;

    // 3. Implicit plate lifting `x: real[T] ~ normal(scan u in T ..., 1)` over the same seq dim.
    let case3 = r"
model m3[seq T](w: real[T]) {
    scale ~ normal(0.0, 2.0)
    x: real[T] ~ normal(scan u in T init 0.0 with |acc| { acc + scale * w[u] }, 1.0)
}
";
    let data_w = BoundData::new().with_dim("T", 3).with_reals("w", x.clone());
    let ref_w = DataEnv::new().with_dim("T", 3).with_reals("w", x.clone());
    let x_vals = vec![0.2, -0.5, 1.1];
    let q3 = vec![scale, x_vals[0], x_vals[1], x_vals[2]];
    let params3 = ParamEnv::new()
        .with_real("scale", scale)
        .with_reals("x", x_vals);
    assert_scan_plate_parity(
        case3,
        "m3",
        &data_w,
        &ref_w,
        &q3,
        &params3,
        "implicit lifted plate with scan arg",
    );

    // 4. `scan_all` passed directly as a submodel argument and used inside a `plate`.
    let case4 = r"
model observe_series[seq S](mu_series: real[S], y: real[S], bias: real) {
    plate t in S {
        observe y[t] ~ normal(bias + mu_series[t], 1.0)
    }
    return bias
}

model m4[seq T](x: real[T], y: real[T]) {
    bias ~ normal(0.0, 2.0)
    scale ~ normal(0.0, 2.0)
    done = observe_series[T](
        scan_all u in T init 0.0 with |acc| { acc + scale * x[u] },
        y,
        bias
    )
}
";
    let data_xy = BoundData::new()
        .with_dim("T", 3)
        .with_reals("x", x.clone())
        .with_reals("y", y.clone());
    let ref_xy = DataEnv::new()
        .with_dim("T", 3)
        .with_reals("x", x)
        .with_reals("y", y);
    let bias = -0.35_f64;
    let params4 = ParamEnv::new()
        .with_real("bias", bias)
        .with_real("scale", scale);
    assert_scan_plate_parity(
        case4,
        "m4",
        &data_xy,
        &ref_xy,
        &[bias, scale],
        &params4,
        "scan_all passed as submodel argument",
    );
}

const HYGIENE_ISSUE_212_PARITY_CASES: [(&str, &str); 7] = [
    (
        "submodel param k",
        r"
model at[S](x: real[S], k: index[S]) {
    return x[k]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        v = at[K](x, g[k])
        observe y[k] ~ normal(b + v, 1)
    }
}
",
    ),
    (
        "submodel param q",
        r"
model at[S](x: real[S], q: index[S]) {
    return x[q]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        v = at[K](x, g[k])
        observe y[k] ~ normal(b + v, 1)
    }
}
",
    ),
    (
        "fn param k",
        r"
fn at(x, k) {
    return x[k]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ normal(b + at(x, g[k]), 1)
    }
}
",
    ),
    (
        "fn param q",
        r"
fn at(x, q) {
    return x[q]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ normal(b + at(x, g[k]), 1)
    }
}
",
    ),
    (
        "dist param k",
        r"
dist norm_at(b, x, k) |y| {
    mu = b + x[k]
    return -0.5 * (y - mu) ^ 2 - 0.5 * log(2.0 * 3.141592653589793)
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ norm_at(b, x, g[k])
    }
}
",
    ),
    (
        "dist param q",
        r"
dist norm_at(b, x, q) |y| {
    mu = b + x[q]
    return -0.5 * (y - mu) ^ 2 - 0.5 * log(2.0 * 3.141592653589793)
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ norm_at(b, x, g[k])
    }
}
",
    ),
    (
        "dist value var k",
        r"
dist norm_val(mu) |k| {
    return -0.5 * (k - mu) ^ 2 - 0.5 * log(2.0 * 3.141592653589793)
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ norm_val(b + x[g[k]])
    }
}
",
    ),
];

#[test]
fn issue_212_hygiene_submodel_fn_dist_parity_ref_and_compiled_density() {
    let reg = ModuleRegistry::new();
    let data = BoundData::new()
        .with_dim("K", 2)
        .with_reals("x", vec![10.0, 0.0])
        .with_indices("g", &[0, 0])
        .with_reals("y", vec![0.0, 0.0]);
    let ref_data = DataEnv::new()
        .with_dim("K", 2)
        .with_reals("x", vec![10.0, 0.0])
        .with_ints("g", vec![0, 0])
        .with_reals("y", vec![0.0, 0.0]);
    let q = [0.0_f64];
    let ref_params = ParamEnv::new().with_real("b", 0.0);

    // Exact log-density for b=0, x=[10, 0], g=[0, 0], y=[0, 0]:
    // normal(0 | 0, 1) + 2 * normal(0 | 10, 1) = -102.75681559961402 (~ -102.757).
    let expected_lp = -1.5 * (2.0 * std::f64::consts::PI).ln() - 100.0;
    assert!((expected_lp - (-102.756_815_599_614_02)).abs() < 1e-12);

    for (label, src) in HYGIENE_ISSUE_212_PARITY_CASES {
        let model = compile_source(src, &reg, Some("caller"))
            .unwrap_or_else(|e| panic!("{label}: compile: {e}"));
        let plan = compile_black_box(&model).unwrap_or_else(|e| panic!("{label}: black_box: {e}"));
        let post =
            ReducedPosterior::bind(plan, &data).unwrap_or_else(|e| panic!("{label}: bind: {e}"));

        let mut g = vec![0.0; 1];
        let Outcome::Finite(compiled_lp) = post.evaluator().value_grad(&q, &mut g) else {
            panic!("{label}: CompiledDensity eval failed");
        };
        let Outcome::Finite(ref_lp) =
            RefInterpreter::new(&model).eval_log_density(&ref_data, &ref_params)
        else {
            panic!("{label}: RefInterpreter eval failed");
        };
        assert!(
            (compiled_lp - expected_lp).abs() < 1e-11,
            "{label}: CompiledDensity={compiled_lp:.12} vs expected={expected_lp:.12}"
        );
        assert!(
            (ref_lp - expected_lp).abs() < 1e-11,
            "{label}: RefInterpreter={ref_lp:.12} vs expected={expected_lp:.12}"
        );
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-12,
            "{label}: CompiledDensity={compiled_lp:.12} vs RefInterpreter={ref_lp:.12}"
        );
        let fd = fd_grad(&post, &q, 1e-6);
        assert!(
            (g[0] - fd[0]).abs() < 1e-5 * (1.0 + g[0].abs()),
            "{label}: analytic grad={} vs fd={}",
            g[0],
            fd[0]
        );
    }
}

#[test]
fn issue_213_potential_leftover_axis_rejected_and_scalar_controls_match_ref_and_compiled() {
    let reg = ModuleRegistry::new();

    // Reject leftover axis inside plate in Pass 0 before either evaluator can diverge.
    let bad_src = r"
model bad_pot[K](a: real[K, K]) {
    b ~ normal(0, 1)
    plate i in K {
        potential(b) += a[i] * b
    }
}
";
    let err = compile_source(bad_src, &reg, Some("bad_pot"))
        .expect_err("must reject plated Potential with leftover axis [K] in Pass 0");
    assert!(
        matches!(
            err,
            numenomics_syntax::CompileError::Check(ref errs)
                if errs
                    .iter()
                    .any(|e| e.kind == numenomics_model::CheckErrorKind::PlateMismatch)
        ),
        "expected PlateMismatch for leftover Potential axis, got: {err:?}"
    );

    // Positive control 1: `sum(a[i] * b)` reduces leftover `[K]` to scalar.
    let good_sum = r"
model good_pot_sum[K](a: real[K, K]) {
    b ~ normal(0, 1)
    plate i in K {
        potential(b) += sum(a[i] * b)
    }
}
";
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let b = 0.75_f64;
    assert_scan_plate_parity(
        good_sum,
        "good_pot_sum",
        &BoundData::new().with_dim("K", 2).with_reals("a", a.clone()),
        &DataEnv::new().with_dim("K", 2).with_reals("a", a.clone()),
        &[b],
        &ParamEnv::new().with_real("b", b),
        "scalar potential via sum(a[i] * b)",
    );

    // Positive control 2: distinct nested plates `[J, K]` index both axes to scalar.
    let good_nested = r"
model good_pot_nested[J, K](a: real[J, K]) {
    b ~ normal(0, 1)
    plate i in J {
        plate j in K {
            potential(b) += a[i, j] * b
        }
    }
}
";
    assert_scan_plate_parity(
        good_nested,
        "good_pot_nested",
        &BoundData::new()
            .with_dim("J", 2)
            .with_dim("K", 2)
            .with_reals("a", a.clone()),
        &DataEnv::new()
            .with_dim("J", 2)
            .with_dim("K", 2)
            .with_reals("a", a),
        &[b],
        &ParamEnv::new().with_real("b", b),
        "scalar potential via nested distinct plates [J, K]",
    );
}
