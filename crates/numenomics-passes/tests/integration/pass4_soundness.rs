//! Soundness of the certified Gaussian block elimination (Pass 4) and its data binding.
//!
//! The reduced marginal is checked against the zero-shared-kernel reference interpreter through
//! Bayes' identity `p(y | h) = p(y, a | h) / p(a | y, h)`, which holds at every `a`.

use numenomics_cert::{
    CertError, CertWitness, ObsIndexSpec, ObsScaleSpec, RewriteCertificate, classify_obs_scale,
    verify_certificate,
};
use numenomics_model::{
    Atom, DecisionStatus, ExprId, ExprKind, Factor, FactorId, FactorKind, Literal, Model,
    Posterior, SourceSpan,
};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan, reconstruction_seed,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::f64::consts::PI;

/// Four groups, the third empty, with unsorted membership.
const GROUPS: [usize; 7] = [3, 0, 0, 1, 3, 0, 1];
const N_GROUPS: usize = 4;

fn grouped_model(se_dim: &str, obs_sd: &str) -> String {
    format!(
        r"
model grouped[Group, Obs](
    g: index[Group][Obs], h: index[Group][Obs], se: positive[{se_dim}], y: real[Obs]
) {{
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate j in Group {{
        alpha[j] ~ normal(mu, tau)
    }}
    plate i in Obs {{
        observe y[i] ~ normal(alpha[g[i]], {obs_sd})
    }}
}}
"
    )
}

const HOMOSCEDASTIC: &str = r"
model homoscedastic[Group, Obs](g: index[Group][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate j in Group {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[g[i]], sigma)
    }
}
";

fn compile(source: &str) -> Model {
    compile_source(source, &ModuleRegistry::new(), None).expect("compile")
}

fn plan(model: &Model) -> CompiledPlan {
    compile_plan(model, CompileOptions::default()).expect("plan")
}

fn grouped_data(y: &[f64]) -> BoundData {
    BoundData::new()
        .with_dim("Group", N_GROUPS)
        .with_dim("Obs", GROUPS.len())
        .with_indices("g", &GROUPS)
        .with_indices("h", &[0, 1, 2, 3, 0, 1, 2])
        .with_reals("y", y.to_vec())
}

fn ref_env(data: &BoundData) -> DataEnv {
    DataEnv {
        dim_sizes: data.dim_sizes.clone(),
        reals: data.reals.clone(),
        ints: data.ints.clone(),
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={:.3e} > {tol:.1e}",
        (actual - expected).abs()
    );
}

fn value(posterior: &ReducedPosterior, q: &[f64]) -> f64 {
    let mut g = vec![0.0; q.len()];
    posterior
        .evaluator()
        .value_grad(q, &mut g)
        .as_finite()
        .expect("finite")
}

/// Compares the analytic gradient with a fourth-order central difference.
fn check_gradient(posterior: &ReducedPosterior, q: &[f64], label: &str) {
    let mut grad = vec![0.0; q.len()];
    posterior
        .evaluator()
        .value_grad(q, &mut grad)
        .as_finite()
        .expect("finite");
    for (j, &g) in grad.iter().enumerate() {
        let h = 1e-3;
        let at = |step: f64| {
            let mut p = q.to_vec();
            p[j] += step;
            value(posterior, &p)
        };
        let fd = (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h);
        assert_close(g, fd, 1e-7 * (1.0 + g.abs()), &format!("{label} grad[{j}]"));
    }
}

/// `ln p(y, a | h) - ln p(a | y, h)` from the reference interpreter, with `a` placed `z`
/// conditional standard deviations from its conditional mean.
fn reference_marginal(
    model: &Model,
    data: &BoundData,
    posterior: &ReducedPosterior,
    q: &[f64],
    params: ParamEnv,
    z: f64,
) -> f64 {
    let moments = posterior.conditional_moments(q, 0).expect("moments");
    let alpha: Vec<f64> = moments.iter().map(|(m, sd)| m + z * sd).collect();
    let log_cond: f64 = moments
        .iter()
        .map(|(_, sd)| -0.5 * (2.0 * PI).ln() - sd.ln() - 0.5 * z * z)
        .sum();
    RefInterpreter::new(model)
        .eval_log_density(&ref_env(data), &params.with_reals("alpha", alpha))
        .as_finite()
        .expect("reference")
        - log_cond
}

// ----------------------------------------------------------------------------
// Certified marginal, known and shared observation scales
// ----------------------------------------------------------------------------

#[test]
fn known_scale_marginal_matches_reference_for_both_indexings() {
    let y = [1.3, -0.4, 0.2, 2.5, 0.9, -1.1, 3.0];
    let per_obs = vec![0.5, 1.2, 0.7, 2.0, 0.9, 0.3, 1.5];
    let per_group = vec![0.5, 1.2, 0.7, 2.0];
    for (se_dim, obs_sd, se) in [("Obs", "se[i]", per_obs), ("Group", "se[g[i]]", per_group)] {
        let model = compile(&grouped_model(se_dim, obs_sd));
        let plan = plan(&model);
        assert_eq!(plan.eliminations.len(), 1, "{obs_sd}");
        let data = grouped_data(&y).with_reals("se", se);
        let posterior = ReducedPosterior::bind(plan, &data).expect("bind");
        let (mu, tau) = (0.7_f64, 1.6_f64);
        let q = [mu, tau.ln()];
        for z in [0.0, 0.8, -1.7] {
            let params = ParamEnv::new().with_real("mu", mu).with_real("tau", tau);
            let expected = reference_marginal(&model, &data, &posterior, &q, params, z);
            // The evaluator adds the log-Jacobian `ln tau` of the positive bijector.
            assert_close(value(&posterior, &q) - tau.ln(), expected, 1e-11, obs_sd);
        }
        check_gradient(&posterior, &q, obs_sd);

        // The empty group keeps its prior, and its draws are not degenerate.
        let (mean, sd) = posterior.conditional_moments(&q, 0).expect("moments")[2];
        assert_close(mean, mu, 1e-15, "empty group mean");
        assert_close(sd, tau, 1e-15, "empty group sd");
        let draw = posterior.reconstruct(&q, 3).expect("reconstruct");
        assert!((draw.values["alpha"][2] - mu).abs() > 1e-6);
    }
}

/// `se[i]` and `se[g[i]]` agree on data that repeat the group scale, and differ otherwise.
#[test]
fn scale_indexing_is_not_confused_when_the_dims_have_equal_size() {
    let y = [0.3, -0.9, 1.4, 0.1];
    let g = [1_usize, 1, 0, 3];
    let se = [0.4, 2.0, 1.0, 0.6];
    let logp = |se_dim: &str, obs_sd: &str, se: Vec<f64>| {
        let model = compile(&grouped_model(se_dim, obs_sd));
        let data = BoundData::new()
            .with_dim("Group", 4)
            .with_dim("Obs", 4)
            .with_indices("g", &g)
            .with_indices("h", &g)
            .with_reals("y", y.to_vec())
            .with_reals("se", se);
        value(
            &ReducedPosterior::bind(plan(&model), &data).expect("bind"),
            &[0.2, 0.1],
        )
    };
    let by_group = logp("Group", "se[g[i]]", se.to_vec());
    let by_obs = logp("Obs", "se[i]", se.to_vec());
    let gathered = logp("Obs", "se[i]", g.iter().map(|&k| se[k]).collect());
    assert_close(by_group, gathered, 1e-13, "gathered scale");
    assert!((by_group - by_obs).abs() > 0.1);
}

#[test]
fn homoscedastic_marginal_matches_reference() {
    let model = compile(HOMOSCEDASTIC);
    let data = grouped_data(&[1.3, -0.4, 0.2, 2.5, 0.9, -1.1, 3.0]);
    let posterior = ReducedPosterior::bind(plan(&model), &data).expect("bind");
    let (mu, tau, sigma) = (-0.3_f64, 0.8_f64, 1.4_f64);
    let q = [mu, tau.ln(), sigma.ln()];
    let params = ParamEnv::new()
        .with_real("mu", mu)
        .with_real("tau", tau)
        .with_real("sigma", sigma);
    let expected = reference_marginal(&model, &data, &posterior, &q, params, 0.6);
    let actual = value(&posterior, &q) - tau.ln() - sigma.ln();
    assert_close(actual, expected, 1e-11, "homoscedastic marginal");
    check_gradient(&posterior, &q, "homoscedastic");
}

/// Shifting data, `mu`, and the center of its prior by a common level changes nothing. Raw second
/// moments at `1e9` would carry an absolute error of about `100`.
#[test]
fn large_common_level_does_not_cancel() {
    let base = [1.0, -1.0, 1.0, -1.0, 0.5, -1.0, 1.0];
    let eval = |source: &str, level: f64, rest: &[f64]| {
        let centered = format!("mu ~ normal({level:.1}, 5)");
        let model = compile(&source.replace("mu ~ normal(0, 5)", &centered));
        let y: Vec<f64> = base.iter().map(|v| v + level).collect();
        let data = grouped_data(&y).with_reals("se", vec![0.5, 1.2, 0.7, 2.0, 0.9, 0.3, 1.5]);
        let posterior = ReducedPosterior::bind(plan(&model), &data).expect("bind");
        let mut q = vec![level + 0.25];
        q.extend_from_slice(rest);
        let mut out = vec![0.0; q.len()];
        let logp = posterior
            .evaluator()
            .value_grad(&q, &mut out)
            .as_finite()
            .expect("finite");
        out.push(logp);
        out
    };
    for (source, rest) in [
        (grouped_model("Obs", "se[i]").as_str(), vec![0.3]),
        (HOMOSCEDASTIC, vec![0.3, -0.2]),
    ] {
        let (origin, shifted) = (eval(source, 0.0, &rest), eval(source, 1e9, &rest));
        for (j, (a, b)) in shifted.iter().zip(&origin).enumerate() {
            assert_close(*a, *b, 1e-11, &format!("level-shifted output {j}"));
        }
    }
}

/// The same level against the reference interpreter.
#[test]
fn large_level_marginal_matches_reference() {
    let source = HOMOSCEDASTIC.replace("mu ~ normal(0, 5)", "mu ~ normal(1000000000.0, 5)");
    let model = compile(&source);
    let level = 1e9;
    let y: Vec<f64> = [1.0, -1.0, 1.0, -1.0, 0.5, -1.0, 1.0]
        .iter()
        .map(|v| v + level)
        .collect();
    let data = grouped_data(&y);
    let posterior = ReducedPosterior::bind(plan(&model), &data).expect("bind");
    let (mu, tau, sigma) = (level + 0.25, 1.3_f64, 0.8_f64);
    let q = [mu, tau.ln(), sigma.ln()];
    let params = ParamEnv::new()
        .with_real("mu", mu)
        .with_real("tau", tau)
        .with_real("sigma", sigma);
    // At the conditional mean the rounding of `alpha` to a multiple of 1e-7 is second order.
    let expected = reference_marginal(&model, &data, &posterior, &q, params, 0.0);
    let actual = value(&posterior, &q) - tau.ln() - sigma.ln();
    assert_close(actual, expected, 1e-11, "marginal at level 1e9");
}

#[test]
fn iid_normal_likelihood_survives_a_large_level() {
    let model = compile(
        r"
model iid[Obs](y: real[Obs]) {
    mu ~ normal(1000000000.0, 5)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma)
    }
}
",
    );
    let data = BoundData::new()
        .with_dim("Obs", 4)
        .with_reals("y", vec![1e9 + 1.0, 1e9 - 1.0, 1e9 + 0.5, 1e9 + 2.0]);
    let posterior = ReducedPosterior::bind(plan(&model), &data).expect("bind");
    let (mu, sigma) = (1e9 + 0.25, 1.2_f64);
    let q = [mu, sigma.ln()];
    let params = ParamEnv::new()
        .with_real("mu", mu)
        .with_real("sigma", sigma);
    let expected = RefInterpreter::new(&model)
        .eval_log_density(&ref_env(&data), &params)
        .as_finite()
        .expect("reference");
    assert_close(
        value(&posterior, &q) - sigma.ln(),
        expected,
        1e-12,
        "iid at level 1e9",
    );
}

// ----------------------------------------------------------------------------
// Certificates and data that must be refused
// ----------------------------------------------------------------------------

#[test]
fn foreign_scale_index_is_neither_eliminated_nor_certified() {
    let foreign = compile(&grouped_model("Group", "se[h[i]]"));
    let skipped = plan(&foreign);
    assert!(skipped.eliminations.is_empty());
    assert!(skipped.decisions.iter().any(|d| {
        d.pass == 4 && d.status == DecisionStatus::Skipped && d.reason.contains("observation scale")
    }));

    // Forge the certificate of the sound model onto a density whose scale goes through `h`.
    let sound = compile(&grouped_model("Group", "se[g[i]]"));
    let sound_plan = plan(&sound);
    let elim = &sound_plan.eliminations[0];
    let CertWitness::LogQuadBlockDiag(witness) = &elim.certificate.witness else {
        panic!("expected a LogQuadBlockDiag witness");
    };
    let mut pre = sound_plan.pre_density.clone();
    let mut post = elim.rewrite.post.clone();
    let (g, h) = (
        sound.var_by_name("g").expect("g").id,
        sound.var_by_name("h").expect("h").id,
    );
    let spec = |index_map_var| ObsIndexSpec::IndexedMap {
        obs_dim: sound.dim_by_name("Obs").expect("Obs").id,
        index_map_var,
    };
    let se = sound.var_by_name("se").expect("se").id;
    let classify = |map| classify_obs_scale(&pre, witness.obs_sd, witness.plate_dim, &spec(map));
    assert_eq!(classify(g), Some(ObsScaleSpec::PerGroup(se)));
    assert_eq!(classify(h), None);

    let mut witness = witness.clone();
    for d in [&mut pre, &mut post] {
        let refer = |atom| ExprKind::Atom {
            atom,
            dims: Vec::new(),
        };
        let syn = SourceSpan::SYNTHETIC;
        let se_ref = d.exprs.push(refer(Atom::Ref(se)), syn);
        let h_ref = d.exprs.push(refer(Atom::Ref(h)), syn);
        let ObsIndexSpec::IndexedMap { obs_dim, .. } = witness.obs_index else {
            panic!("expected an indexed observation");
        };
        let i = d.exprs.push(refer(Atom::PlateIndex(obs_dim)), syn);
        let h_i = d.exprs.push(
            ExprKind::Gather {
                source: h_ref,
                dim: obs_dim,
                axis: 0,
                index: i,
            },
            syn,
        );
        let foreign_sd = d.exprs.push(
            ExprKind::Gather {
                source: se_ref,
                dim: witness.plate_dim,
                axis: 0,
                index: h_i,
            },
            syn,
        );
        for f in &mut d.factors {
            if f.id == witness.obs_factor_id
                && let FactorKind::Dist { args, .. } = &mut f.kind
            {
                args[1] = foreign_sd;
                witness.obs_sd = foreign_sd;
            }
        }
    }
    let forged = RewriteCertificate::seal(
        elim.certificate.rule_id.clone(),
        elim.certificate.theorem.clone(),
        pre.model_hash,
        pre.content_hash(),
        post.content_hash(),
        CertWitness::LogQuadBlockDiag(witness),
    );
    assert!(matches!(
        verify_certificate(&pre, &post, &forged),
        Err(CertError::InvalidObsFactor(msg)) if msg.contains("obs_sd")
    ));
}

#[test]
fn invalid_observations_and_scales_are_refused_at_bind() {
    let y = vec![0.0; GROUPS.len()];
    let model = compile(&grouped_model("Obs", "se[i]"));
    let bind = |y: &[f64], se: Vec<f64>| {
        ReducedPosterior::bind(plan(&model), &grouped_data(y).with_reals("se", se))
    };
    assert!(bind(&y, vec![1.0; 7]).is_ok());
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut se = vec![1.0; 7];
        se[4] = bad;
        assert!(bind(&y, se).is_err(), "scale {bad} accepted");
    }
    assert!(bind(&y, vec![1.0; N_GROUPS]).is_err(), "wrong length");
    let mut bad_y = y;
    bad_y[2] = f64::NAN;
    assert!(bind(&bad_y, vec![1.0; 7]).is_err(), "NaN observation");
}

// ----------------------------------------------------------------------------
// Exhaustive factor accounting
// ----------------------------------------------------------------------------

#[test]
fn unhandled_factors_and_modifiers_are_refused() {
    let model = compile(HOMOSCEDASTIC);
    let data = grouped_data(&[0.0; 7]);
    let refused = |plan: CompiledPlan, needle: &str| {
        let err = ReducedPosterior::bind(plan, &data).expect_err(needle);
        assert!(err.contains(needle), "`{err}` lacks `{needle}`");
    };
    let clean = plan(&model);
    let clean_post = ReducedPosterior::bind(clean.clone(), &data).expect("clean plan binds");

    let extra = |kind| Factor {
        id: FactorId(1_000),
        plates: Vec::new(),
        kind,
        modifier: None,
        span: SourceSpan::SYNTHETIC,
    };
    let expr = ExprId(0);
    // Unhandled factor kinds (`Table`, `LogQuad`) must still be refused loudly even on a plan
    // whose certificate chain is valid (`optimize = 0`, `pre_density == post_constrained`).
    let mut with_table = compile_plan(
        &model,
        CompileOptions {
            optimize: 0,
            certified: true,
            ..CompileOptions::default()
        },
    )
    .expect("optimize=0 plan");
    let table_factor = extra(FactorKind::Table {
        finite_vars: Vec::new(),
        logits: expr,
    });
    with_table.pre_density.factors.push(table_factor.clone());
    with_table.post_constrained.factors.push(table_factor);
    refused(with_table, "Table");

    // Surviving `Potential` factors are lowered through `CompiledDensity` (not skipped!).
    // Adding `potential(mu) += mu` must preserve Pass 4 certification and shift log-density by `+mu`.
    let with_potential_src = HOMOSCEDASTIC.replace(
        "mu ~ normal(0, 5)",
        "mu ~ normal(0, 5)\n    potential(mu) += mu",
    );
    let with_potential_model = compile(&with_potential_src);
    let with_potential = plan(&with_potential_model);
    assert_eq!(with_potential.eliminations.len(), 1);
    let pot_post = ReducedPosterior::bind(with_potential, &data).expect("potential binds");
    let q = [1.25_f64, 0.2, -0.3];
    assert_close(
        value(&pot_post, &q) - value(&clean_post, &q),
        1.25,
        1e-12,
        "potential factor is evaluated rather than skipped",
    );
    check_gradient(&pot_post, &q, "potential");

    // Surviving distribution modifiers (`weight`, `trunc`, `cens`) are lowered and must match
    // `RefInterpreter` exactly (and enforce truncation support bounds).
    for modifier in ["weight(0.5)", "trunc(-1, 1)", "cens(0, _)"] {
        let modified = HOMOSCEDASTIC.replace(
            "mu ~ normal(0, 5)",
            &format!("mu ~ normal(0, 5) | {modifier}"),
        );
        let mod_model = compile(&modified);
        let mod_post = ReducedPosterior::bind(plan(&mod_model), &data).expect(modifier);
        let (mu, tau, sigma) = (0.35_f64, 0.9_f64, 1.1_f64);
        let q_mod = [mu, tau.ln(), sigma.ln()];
        let params = ParamEnv::new()
            .with_real("mu", mu)
            .with_real("tau", tau)
            .with_real("sigma", sigma);
        let expected = reference_marginal(&mod_model, &data, &mod_post, &q_mod, params, 0.4);
        let actual = value(&mod_post, &q_mod) - tau.ln() - sigma.ln();
        assert_close(actual, expected, 1e-11, modifier);
        check_gradient(&mod_post, &q_mod, modifier);
        if modifier == "trunc(-1, 1)" {
            let mut g = [0.0; 3];
            assert_eq!(
                mod_post.evaluator().value_grad(&[2.0, 0.0, 0.0], &mut g),
                numenomics_model::Outcome::OutsideSupport
            );
        }
    }
}

// ----------------------------------------------------------------------------
// Gradients in sampled prior hyperparameters
// ----------------------------------------------------------------------------

#[test]
#[allow(clippy::many_single_char_names)]
fn hyperparameter_gradients_match_finite_differences_and_reference() {
    // Every argument is itself sampled. `p`, `r`, `s` are positive, `m` is real.
    let cases = [
        ("real", "normal(m, s)"),
        ("real", "cauchy(m, s)"),
        ("real", "student_t(p, m, s)"),
        ("positive", "half_normal(s)"),
        ("positive", "half_cauchy(s)"),
        ("positive", "half_student_t(p, s)"),
        ("positive", "exponential(r)"),
        ("positive", "log_normal(m, s)"),
        ("positive", "gamma(p, r)"),
        ("positive", "inv_gamma(p, r)"),
        ("interval(0, 1)", "beta(p, r)"),
    ];
    let (m, p, r, s) = (0.4_f64, 2.3_f64, 1.7_f64, 0.9_f64);
    for (support, dist) in cases {
        let model = compile(&format!(
            r"
model hyper() {{
    m ~ normal(0, 2)
    p: positive ~ gamma(3, 1)
    r: positive ~ gamma(2, 1)
    s: positive ~ half_normal(2)
    x: {support} ~ {dist}
}}
"
        ));
        let posterior = ReducedPosterior::bind(plan(&model), &BoundData::new()).expect("bind");
        let x = 0.6_f64;
        let q = posterior.inverse_transform(&[m, p, r, s, x]).expect("q");
        check_gradient(&posterior, &q, dist);

        let (_, log_jac) = posterior.forward_transform(&q).expect("forward");
        let params = ParamEnv::new()
            .with_real("m", m)
            .with_real("p", p)
            .with_real("r", r)
            .with_real("s", s)
            .with_real("x", x);
        let expected = RefInterpreter::new(&model)
            .eval_log_density(&DataEnv::new(), &params)
            .as_finite()
            .expect("reference");
        assert_close(value(&posterior, &q) - log_jac, expected, 1e-11, dist);
    }
}

// ----------------------------------------------------------------------------
// Independence of the reconstruction streams
// ----------------------------------------------------------------------------

fn correlation(pairs: &[(f64, f64)]) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let n = pairs.len() as f64;
    let (ma, mb) = pairs
        .iter()
        .fold((0.0, 0.0), |(a, b), (x, y)| (a + x / n, b + y / n));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in pairs {
        ab += (x - ma) * (y - mb);
        aa += (x - ma) * (x - ma);
        bb += (y - mb) * (y - mb);
    }
    ab / (aa * bb).sqrt()
}

/// With `SplitMix64` seeded by an arithmetic progression, draw `d + 2` repeated draw `d` shifted
/// by two groups, at correlation 1.
#[test]
fn successive_draws_do_not_share_shifted_streams() {
    const DRAWS: u64 = 400;
    let model = compile(HOMOSCEDASTIC);
    let groups = 24;
    let data = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("Obs", 1)
        .with_indices("g", &[0])
        .with_reals("y", vec![0.0]);
    let posterior = ReducedPosterior::bind(plan(&model), &data).expect("bind");
    let q = [0.0, 0.0, 0.0];
    let draws: Vec<Vec<f64>> = (0..DRAWS)
        .map(|d| {
            let seed = reconstruction_seed(42, 0, d);
            posterior.reconstruct(&q, seed).expect("draw").values["alpha"].clone()
        })
        .collect();
    for lag in 1..=3 {
        for shift in 0..=4 {
            let pairs: Vec<(f64, f64)> = draws
                .windows(lag + 1)
                .flat_map(|w| (1..groups - shift).map(|k| (w[0][k + shift], w[lag][k])))
                .collect();
            // About 8000 pairs, so 0.06 is more than five standard errors.
            let rho = correlation(&pairs);
            assert!(rho.abs() < 0.06, "lag {lag}, shift {shift}: rho = {rho}");
        }
    }
    let seeds = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(c, d)| reconstruction_seed(42, c, d));
    for (i, s) in seeds.iter().enumerate() {
        assert!(!seeds[..i].contains(s));
    }
}

/// Two Gaussian blocks and an HMM path reconstructed from one seed.
#[test]
fn blocks_of_one_draw_use_independent_streams() {
    const DRAWS: u64 = 4_000;
    let model = compile(
        r"
model joint[Group, seq Time, State](y: real[Group], w: real[Group], x: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    loc: real[State] ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate j in Group {
        a[j] ~ normal(0, 1)
        b[j] ~ normal(0, 1)
        observe y[j] ~ normal(a[j], 1)
        observe w[j] ~ normal(b[j], 1)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t > 0, trans[z[t - 1]], pi))
        observe x[t] ~ normal(loc[z[t]], sigma)
    }
}
",
    );
    let plan = plan(&model);
    assert_eq!((plan.eliminations.len(), plan.hmm_marginals.len()), (2, 1));
    let data = BoundData::new()
        .with_dim("Group", 1)
        .with_dim("Time", 1)
        .with_dim("State", 2)
        .with_reals("y", vec![0.0])
        .with_reals("w", vec![0.0])
        .with_reals("x", vec![0.0]);
    let posterior = ReducedPosterior::bind(plan, &data).expect("bind");
    let q = vec![0.0; posterior.layout().total_dim];
    let mut gaussians = Vec::new();
    let mut with_path = Vec::new();
    for d in 0..DRAWS {
        let draw = posterior
            .reconstruct(&q, reconstruction_seed(7, 0, d))
            .expect("draw");
        let (a, b, z) = (
            draw.values["a"][0],
            draw.values["b"][0],
            draw.values["z"][0],
        );
        gaussians.push((a, b));
        // `z` thresholds its uniform; under a shared stream that uniform sets `|a|`.
        with_path.push((a * a, z));
    }
    for (label, pairs) in [("a/b", gaussians), ("a²/z", with_path)] {
        let rho = correlation(&pairs);
        assert!(rho.abs() < 0.08, "{label}: rho = {rho}");
    }
}

#[test]
fn literal_scale_is_a_known_scalar() {
    let model = compile(&HOMOSCEDASTIC.replace("alpha[g[i]], sigma", "alpha[g[i]], 2.0"));
    let data = grouped_data(&[1.0; 7]);
    let plan = plan(&model);
    let obs_sd = plan.eliminations[0].obs_sd;
    assert!(matches!(
        plan.pre_density.exprs.get(obs_sd).map(|n| &n.kind),
        Some(ExprKind::Atom {
            atom: Atom::Const(Literal::Real(_)),
            ..
        })
    ));
    let posterior = ReducedPosterior::bind(plan, &data).expect("bind");
    check_gradient(&posterior, &[0.3, 0.2, -0.1], "literal scale");
}

// ----------------------------------------------------------------------------
// Astra Wave 0 review regressions
// ----------------------------------------------------------------------------

#[test]
fn extreme_heteroscedastic_weighted_scatter_is_order_invariant() {
    let model = compile(&grouped_model("Obs", "se[i]"));
    let forward = BoundData::new()
        .with_dim("Group", 1)
        .with_dim("Obs", 2)
        .with_indices("g", &[0, 0])
        .with_indices("h", &[0, 0])
        .with_reals("y", vec![10.0, 0.0])
        .with_reals("se", vec![1.0, 1e-9]);
    let reversed = BoundData::new()
        .with_dim("Group", 1)
        .with_dim("Obs", 2)
        .with_indices("g", &[0, 0])
        .with_indices("h", &[0, 0])
        .with_reals("y", vec![0.0, 10.0])
        .with_reals("se", vec![1e-9, 1.0]);

    let p_fwd = ReducedPosterior::bind(plan(&model), &forward).expect("bind fwd");
    let p_rev = ReducedPosterior::bind(plan(&model), &reversed).expect("bind rev");
    let q = [0.0, 0.0]; // mu = 0, tau = 1
    let lp_fwd = value(&p_fwd, &q);
    let lp_rev = value(&p_rev, &q);
    assert_close(lp_fwd, lp_rev, 1e-9, "heteroscedastic order invariance");

    // Exact log-density of y=[10, 0], se=[1, 1e-9] at mu=0, tau=1 has scatter ≈ 100.0
    // so -0.5 * scatter contributes -50.0 (old West update lost this completely).
    let expected_margin = exact_known_se_marginal(0.0, 1.0, &[10.0, 0.0], &[1.0, 1e-9]);
    let zero_y = BoundData::new()
        .with_dim("Group", 1)
        .with_dim("Obs", 2)
        .with_indices("g", &[0, 0])
        .with_indices("h", &[0, 0])
        .with_reals("y", vec![0.0, 0.0])
        .with_reals("se", vec![1.0, 1e-9]);
    let p_zero = ReducedPosterior::bind(plan(&model), &zero_y).expect("bind zero");
    let diff = value(&p_zero, &q) - lp_fwd;
    let exact_diff = exact_known_se_marginal(0.0, 1.0, &[0.0, 0.0], &[1.0, 1e-9]) - expected_margin;
    assert_close(diff, exact_diff, 1e-9, "scatter difference must be ~50.0");
    assert!((diff - 50.0).abs() < 1e-6, "expected ~50.0, got {diff}");
}

fn exact_known_se_marginal(mu: f64, tau: f64, y: &[f64], se: &[f64]) -> f64 {
    let mut total_weight = 0.0;
    let mut weighted_y = 0.0;
    let mut log_scale_sum = 0.0;
    for (&yi, &si) in y.iter().zip(se) {
        let prec = 1.0 / (si * si);
        total_weight += prec;
        weighted_y += prec * yi;
        log_scale_sum += si.ln();
    }
    let y_bar = weighted_y / total_weight;
    let scatter: f64 = y
        .iter()
        .zip(se)
        .map(|(&yi, &si)| (yi - y_bar).powi(2) / (si * si))
        .sum();
    let v = 1.0 + tau * tau * total_weight;
    #[allow(clippy::cast_precision_loss)]
    let n = y.len() as f64;
    -0.5 * n * (2.0 * std::f64::consts::PI).ln()
        - log_scale_sum
        - 0.5 * v.ln()
        - 0.5 * scatter
        - 0.5 * total_weight * (y_bar - mu).powi(2) / v
}

#[test]
fn conditional_reconstruction_preserves_tiny_observation_under_strong_precision() {
    let model = compile(&grouped_model("Obs", "se[i]"));
    let data = BoundData::new()
        .with_dim("Group", 1)
        .with_dim("Obs", 1)
        .with_indices("g", &[0])
        .with_indices("h", &[0])
        .with_reals("y", vec![1e-17])
        .with_reals("se", vec![1e-20]);
    let posterior = ReducedPosterior::bind(plan(&model), &data).expect("bind");
    let q = [1.0, 0.0]; // mu = 1.0, tau = exp(0) = 1.0
    let moments = posterior.conditional_moments(&q, 0).expect("moments");
    let (alpha_mean, alpha_sd) = moments[0];
    assert!(
        (alpha_mean - 1e-17).abs() < 1e-20,
        "expected conditional mean ~1e-17, got {alpha_mean:e}"
    );
    assert!(
        (alpha_sd - 1e-20).abs() < 1e-23,
        "expected conditional sd ~1e-20, got {alpha_sd:e}"
    );
}

#[test]
fn certificate_replay_rejects_tampered_marginal_potential() {
    let model = compile(HOMOSCEDASTIC);
    let compiled = plan(&model);
    let elim = &compiled.eliminations[0];
    let mut tampered_post = elim.rewrite.post.clone();
    let zero_expr = tampered_post.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let marg = tampered_post
        .factors
        .iter_mut()
        .find(|f| {
            matches!(
                &elim.certificate.witness,
                CertWitness::LogQuadBlockDiag(w) if f.id == w.marginal_factor_id
            )
        })
        .expect("marginal factor");
    marg.kind = FactorKind::Potential {
        expr: zero_expr,
        scope: Vec::new(),
        role: numenomics_model::PotentialRole::Raw,
    };
    let resealed = RewriteCertificate::seal(
        &elim.certificate.rule_id,
        &elim.certificate.theorem,
        elim.certificate.model_hash,
        compiled.pre_density.content_hash(),
        tampered_post.content_hash(),
        elim.certificate.witness.clone(),
    );
    assert!(
        verify_certificate(&compiled.pre_density, &tampered_post, &resealed).is_err(),
        "resealed certificate with constant marginal potential must be rejected"
    );
}

#[test]
fn non_centered_discrete_observations_reject_out_of_support_values() {
    let logit_model = compile(
        r"
model logit_nc[Group, Obs: nested(Group, g)](g: index[Group][Obs], y: int[Obs]) {
    mu ~ normal(0, 2)
    tau: positive ~ half_normal(2)
    plate j in Group {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(alpha[g[i]])
    }
}
",
    );
    let bad_logit = BoundData::new()
        .with_dim("Group", 2)
        .with_dim("Obs", 2)
        .with_indices("g", &[0, 1])
        .with_ints("y", vec![0, 2]);
    let err = ReducedPosterior::bind(plan(&logit_model), &bad_logit)
        .expect_err("bernoulli_logit must reject y = 2");
    assert!(err.contains("bernoulli_logit"), "unexpected error: {err}");

    let pois_model = compile(
        r"
model pois_nc[Group, Obs: nested(Group, g)](g: index[Group][Obs], y: real[Obs]) {
    mu ~ normal(0, 2)
    tau: positive ~ half_normal(2)
    plate j in Group {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ poisson_log(alpha[g[i]])
    }
}
",
    );
    for bad_y in [vec![1.5, 2.0], vec![-1.0, 0.0]] {
        let bad_pois = BoundData::new()
            .with_dim("Group", 2)
            .with_dim("Obs", 2)
            .with_indices("g", &[0, 1])
            .with_reals("y", bad_y);
        let err = ReducedPosterior::bind(plan(&pois_model), &bad_pois)
            .expect_err("poisson_log must reject fractional/negative observations");
        assert!(err.contains("poisson_log"), "unexpected error: {err}");
    }
}
