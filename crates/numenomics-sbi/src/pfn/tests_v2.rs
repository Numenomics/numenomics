use super::*;
use std::f64::consts::PI;

fn network(mode: PfnMode) -> DeFinettiEpistemicPFN {
    DeFinettiEpistemicPFN::new(
        PfnConfig {
            mode,
            ..PfnConfig::default()
        },
        &mut Substream::new(33, PhaseDomain::Pilot, 0, 0),
    )
    .unwrap()
}

fn predict(s: &VisibleSpec, c: &Context, q: &[Query]) -> JointPrediction {
    network(PfnMode::Analytic)
        .freeze()
        .unwrap()
        .condition(c, s)
        .unwrap()
        .predict(q)
        .unwrap()
}

fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 2e-10 * (1. + y.abs()), "{x} != {y}");
}

fn scatter(law: &EllipticalMixture, h: usize, i: usize, j: usize) -> f64 {
    bank::dot(&law.factors[h][i], &law.factors[h][j]) + if i == j { law.diag_var[h][i] } else { 0. }
}

fn normalized(law: &EllipticalMixture) {
    near(nn::log_sum_exp(&law.log_weights), 0.);
    assert!(law.log_weights.iter().all(|w| w.is_finite()));
}

#[test]
fn normal_and_student_tails_use_exact_cdf_differences() {
    near(numerics::tail(1., None), 0.158_655_253_931_457_07);
    near(numerics::tail(0.01, Some(1.)), 0.5 - 0.01f64.atan() / PI);
    near(numerics::tail(6., Some(1.)), 0.5 - 6f64.atan() / PI);
    near(numerics::tail(-2., Some(2.)), 0.5 - 1. / 6f64.sqrt());
    let grid = PfnConfig::default().grid(ResponseKind::Continuous);
    let mut logits = vec![0.; grid.cells()];
    model::baseline(&grid, 0., 1., Some(1.), &mut logits, true).unwrap();
    near(logits[0].exp(), 0.5 - 4f64.atan() / PI);
    near(logits[1].exp(), (4f64.atan() - 3.75f64.atan()) / PI);
    near(logits[0], logits[grid.cells() - 1]);
}

#[test]
fn query_moments_scatter_atoms_and_affine_equivariance() {
    let c = Context {
        features: vec![vec![1.]; 2],
        outcomes: vec![1., 3.],
        ..Context::default()
    };
    let q = [
        Query::new(vec![1.]),
        Query {
            rel_precision: 4.,
            ..Query::new(vec![1.])
        },
    ];
    let s = VisibleSpec::default();
    let pred = predict(&s, &c, &q);
    let law = pred.continuous_law().unwrap();
    normalized(law);
    let b = 1. + 0.5 * (10. - 16. / 3.);
    assert_eq!(law.dfs, [Some(6.)]);
    near(scatter(law, 0, 0, 1), b / 9.);
    near(law.diag_var[0][1], b / 12.);
    for (j, w) in [1., 4.].into_iter().enumerate() {
        near(pred.table().affine_shift[j], 4. / 3.);
        near(
            pred.table().affine_scale[j].powi(2),
            b / 2. * (1. / 3. + 1. / w),
        );
    }
    let pushed = predict(
        &VisibleSpec {
            nig_b0: 9.,
            prior_center: 7.,
            prior_scale: Some(3.),
            prior_mean: vec![7.],
            ..s.clone()
        },
        &Context {
            outcomes: vec![10., 16.],
            ..c.clone()
        },
        &q,
    );
    assert_eq!(
        pushed.table().state_cell_counts,
        pred.table().state_cell_counts
    );
    near(
        pushed.table().affine_scale[1],
        3. * pred.table().affine_scale[1],
    );
    near(
        pushed.table().affine_shift[1],
        7. + 3. * pred.table().affine_shift[1],
    );
    let latent = predict(
        &VisibleSpec {
            latent: true,
            ..s.clone()
        },
        &c,
        &[q[0].clone(), q[1].clone(), Query::new(vec![0.])],
    );
    let law = latent.continuous_law().unwrap();
    assert!(law.latent && latent.table().unit_fallback);
    assert_eq!(law.factors[0][0], law.factors[0][1]);
    assert!(law.diag_var[0].iter().all(|&d| d == 0.));
    near(scatter(law, 0, 2, 2), 0.);
    let empty = predict(
        &VisibleSpec {
            prior_center: 9.,
            prior_scale: Some(8.),
            ..s
        },
        &Context::default(),
        &q,
    );
    near(empty.table().affine_shift[1], 9.);
    near(empty.table().affine_scale[1], 8.);
}

#[test]
fn protected_process_and_independent_binary_optimizer_survive_serialization() {
    let task = synthetic::nig(1);
    let mut model = network(PfnMode::Learned);
    let mut optimizer = model.training_state();
    let snapshot = |learner: &DeFinettiEpistemicPFN| {
        learner
            .clone()
            .freeze()
            .unwrap()
            .condition(&task.context, &task.spec)
            .unwrap()
            .predict(&task.queries)
            .unwrap()
    };
    let initial = snapshot(&model);
    let analytic = predict(&task.spec, &task.context, &task.queries);
    assert_eq!(initial.continuous_law(), analytic.continuous_law());
    model
        .train_batch(std::slice::from_ref(&task), &mut optimizer)
        .unwrap();
    let learned = snapshot(&model);
    let law = learned.continuous_law().unwrap();
    normalized(law);
    near(law.log_weights[0].exp(), 0.8);
    assert_eq!(law.means[0], initial.continuous_law().unwrap().means[0]);
    assert_ne!(law.means[1], law.means[0]);
    let binary = TrainingTask {
        spec: VisibleSpec {
            response_kind: ResponseKind::Bernoulli,
            ..VisibleSpec::default()
        },
        context: Context::default(),
        queries: vec![Query::new(vec![1.])],
        outcomes: vec![1.],
    };
    model.train_batch(&[binary], &mut optimizer).unwrap();
    let after = snapshot(&model);
    assert_eq!(after.table(), learned.table());
    assert_eq!(after.continuous_law(), learned.continuous_law());
    let frozen = model.freeze().unwrap();
    let solo = frozen
        .condition(&task.context, &task.spec)
        .unwrap()
        .predict(&task.queries[1..2])
        .unwrap();
    let subset = solo.continuous_law().unwrap();
    assert_eq!(subset.log_weights, law.log_weights);
    for h in 0..2 {
        near(subset.means[h][0], law.means[h][1]);
    }
    let mut old = serde_json::to_value(frozen).unwrap();
    for key in ["binary_gate", "binary_head", "continuous_steps"] {
        old.as_object_mut().unwrap().remove(key);
    }
    old["config"]
        .as_object_mut()
        .unwrap()
        .remove("emit_continuous_law");
    let restored: FrozenPfn = serde_json::from_value(old).unwrap();
    assert!(restored.config().emit_continuous_law);
}

#[test]
fn gp_schur_is_projective_with_repeated_inputs_and_observation_noise() {
    let k: GpKernelSpec = serde_json::from_str(r#"{"kind":"rbf","length_scale":1.0}"#).unwrap();
    let c = Context {
        features: vec![vec![1.]],
        outcomes: vec![2.],
        rel_precision: vec![0.5],
        timestamps: vec![0.],
        ..Context::default()
    };
    let q = |timestamp, rel_precision| Query {
        rel_precision,
        timestamp,
        ..Query::new(vec![1.])
    };
    for latent in [false, true] {
        let s = VisibleSpec {
            gp_kernel: Some(k),
            latent,
            ..VisibleSpec::default()
        };
        let pred = predict(&s, &c, &[q(0., 1.), q(1., 1.), q(1., 4.)]);
        let law = pred.continuous_law().unwrap();
        let k01 = (-0.5f64).exp();
        let c00 = 1.02;
        near(law.means[0][1], 2. * k01 / c00);
        near(scatter(law, 0, 0, 1), k01 - k01 / c00);
        near(scatter(law, 0, 1, 2), 1. - k01 * k01 / c00);
        near(
            scatter(law, 0, 1, 1),
            1. - k01 * k01 / c00 + if latent { 0. } else { 0.01 },
        );
        near(
            scatter(law, 0, 2, 2),
            1. - k01 * k01 / c00 + if latent { 0. } else { 0.0025 },
        );
        assert_eq!(law.dfs, [None]);
        let solo = predict(&s, &c, &[q(1., 4.)]);
        near(
            scatter(solo.continuous_law().unwrap(), 0, 0, 0),
            scatter(law, 0, 2, 2),
        );
        assert_eq!(
            pred.marginal(2).unwrap().counts(),
            solo.marginal(0).unwrap().counts()
        );
    }
}

#[test]
fn group_scales_use_laplace_evidence_and_shared_binary_shifts() {
    let model = network(PfnMode::Analytic).freeze().unwrap();
    let s = VisibleSpec {
        feature_dim: 4,
        pooling_group_dim: Some(2),
        response_kind: ResponseKind::Bernoulli,
        ..VisibleSpec::default()
    };
    let a = vec![0., 0., 1., 0.];
    let b = vec![0., 0., 0., 1.];
    let c = Context {
        features: vec![a.clone(), a.clone(), b.clone(), b],
        outcomes: vec![1., 0., 0., 1.],
        group_ids: vec![0, 0, 1, 1],
        ..Context::default()
    };
    let cache = model.condition(&c, &s).unwrap();
    assert_eq!(cache.banks().len(), 5);
    for (bank, scale) in cache.banks().iter().zip([0.35, 0.7, 1., 1.4, 2.]) {
        near(
            bank.log_evidence,
            -4. * 2f64.ln() - (0.5_f64 * scale * scale).ln_1p(),
        );
    }
    let q = Query::new(a);
    let joint = cache.predict(&[q.clone(), q]).unwrap();
    assert!(joint.continuous_law().is_none());
    assert!(joint.linear_moments(&[1., 1.]).unwrap().variance.unwrap() > 0.51);
    let continuous = VisibleSpec {
        response_kind: ResponseKind::Continuous,
        ..s
    };
    assert_eq!(model.condition(&c, &continuous).unwrap().banks().len(), 5);
    let declared = VisibleSpec {
        prior_precision_diag: vec![1.; 4],
        ..continuous
    };
    assert_eq!(model.condition(&c, &declared).unwrap().banks().len(), 1);
}

#[test]
fn student_map_and_heteroscedastic_predictive_variance() {
    let c = Context {
        features: vec![vec![1.]; 6],
        rel_precision: vec![1., 2., 1., 1., 1., 0.5],
        outcomes: vec![0., 0.1, 0.2, 0., -0.1, 12.],
        ..Context::default()
    };
    let s = VisibleSpec {
        student_nu: Some(3.),
        ..VisibleSpec::default()
    };
    let q = [
        Query::new(vec![1.]),
        Query {
            rel_precision: 4.,
            ..Query::new(vec![1.])
        },
    ];
    let pred = predict(&s, &c, &q);
    let law = pred.continuous_law().unwrap();
    normalized(law);
    let beta = law.means[0][0];
    assert!(beta.abs() < 0.2);
    let mut g = beta;
    let mut h = 1.;
    for (&y, &w) in c.outcomes.iter().zip(&c.rel_precision) {
        let u = w * (y - beta).powi(2);
        g += 4. * w * (beta - y) / (3. + u);
        h += 4. * w * (3. - u) / (3. + u).powi(2);
    }
    assert!(g.abs() < 1e-6);
    near(scatter(law, 0, 0, 1) * 3., 1. / h);
    assert_eq!(law.dfs[0], Some(3.));
    for j in 0..2 {
        let var = law
            .log_weights
            .iter()
            .enumerate()
            .map(|(i, w)| {
                w.exp() * scatter(law, i, j, j) * law.dfs[i].map_or(1., |df| df / (df - 2.))
            })
            .sum::<f64>();
        near(var, 1. / h + if j == 0 { 3. } else { 0.75 });
        near(pred.table().affine_scale[j].powi(2), var);
    }
}

#[test]
fn simplex_ar_has_exact_conditional_innovation_covariance_at_each_node() {
    let mut c = Context::default();
    for i in 0..32 {
        let t = f64::from(i);
        c.timestamps.push(t);
        c.features.push(vec![1., t.sin(), t.cos()]);
        c.outcomes
            .push(0.3 + 0.65 * t.sin() + 0.35 * t.cos() + 0.1 * (t / 2.).sin());
    }
    let s = VisibleSpec {
        feature_dim: 3,
        effect_constraint: Some("simplex_donors".into()),
        residual_ar1: true,
        known_noise_sd: Some(0.2),
        ..VisibleSpec::default()
    };
    let q = |timestamp, features| Query {
        timestamp,
        ..Query::new(features)
    };
    let pred = predict(
        &s,
        &c,
        &[
            q(32., vec![1., 0., 0.]),
            q(33., vec![1., 0., 0.]),
            q(32., vec![1., 1., 1.]),
        ],
    );
    let law = pred.continuous_law().unwrap();
    normalized(law);
    assert_eq!(law.means.len(), 24);
    for i in 0..24 {
        let rho = scatter(law, i, 0, 1) / 0.04;
        assert!((0.2..0.85).contains(&rho));
        near(scatter(law, i, 0, 0), 0.04);
        near(scatter(law, i, 1, 1), 0.04 * (1. + rho * rho));
        near(scatter(law, i, 0, 2), 0.04);
        near(law.means[i][2] - law.means[i][0], 1.);
    }
}

#[test]
fn positive_media_policy_has_zero_support_error() {
    let mut c = Context::default();
    for i in 0..40 {
        let t = f64::from(i);
        let x = 1. + 0.7 * t.sin();
        c.timestamps.push(t);
        c.features.push(vec![1.]);
        c.lag_windows.push(vec![vec![x, 1.], vec![0.6, 0.8]]);
        c.outcomes.push(0.4 + x / (1. + x) + 0.01 * t.cos());
    }
    let q = |spend| Query {
        timestamp: 40.,
        lag_windows: vec![vec![1., 1.], vec![0.6, 0.8]],
        policy_lag_windows: vec![vec![spend, 1.], vec![0.6, 0.8]],
        ..Query::new(vec![1.])
    };
    for latent in [false, true] {
        let s = VisibleSpec {
            effect_constraint: Some("positive_media".into()),
            latent,
            known_noise_sd: Some(0.1),
            ..VisibleSpec::default()
        };
        let pred = predict(&s, &c, &[q(1.), q(1.5), q(0.5)]);
        let law = pred.continuous_law().unwrap();
        normalized(law);
        assert_eq!(law.means.len(), 32);
        for i in 0..32 {
            if latent {
                near(law.means[i][0], 0.);
                assert!(law.means[i][1] > 0.);
                assert!(law.means[i][2] < 0.);
                near(scatter(law, i, 1, 1), 0.);
            } else {
                near(scatter(law, i, 1, 1), 0.01);
                near(law.means[i][0], law.means[i][1]);
                near(law.means[i][0], law.means[i][2]);
            }
        }
    }
}

#[test]
fn blind_discovery_recovers_nonlinear_curve_without_declared_warps() {
    let mut c = Context::default();
    for i in 0..32 {
        let t = f64::from(i);
        let x = t / 5.;
        c.features.push(vec![1., x]);
        c.timestamps.push(t);
        c.outcomes.push(2. * x.sin() + 0.01 * (t * 2.).cos());
    }
    let s = VisibleSpec {
        feature_dim: 2,
        auto_discover: Some(true),
        ..VisibleSpec::default()
    };
    let q = [
        Query::new(vec![1., 1.5]),
        Query::new(vec![1., 4.5]),
        Query::new(vec![1., 2.7]),
    ];
    let pred = predict(&s, &c, &q);
    let law = pred.continuous_law().unwrap();
    normalized(law);
    let gp_mass: f64 = law
        .log_weights
        .iter()
        .zip(law.factors.iter().zip(&law.dfs))
        .filter(|(_, (f, df))| df.is_some() && f[0].len() == q.len())
        .map(|(w, _)| w.exp())
        .sum();
    assert!(gp_mass > 0.95);
    for (j, row) in q.iter().enumerate() {
        let mu = law
            .log_weights
            .iter()
            .zip(&law.means)
            .map(|(w, x)| w.exp() * x[j])
            .sum::<f64>();
        assert!((mu - 2. * row.features[1].sin()).abs() < 0.08);
        near(pred.table().affine_shift[j], mu);
    }
}

#[test]
fn observation_mixture_retains_student_tails_far_outside_grid() {
    for nu in [1., 2., 3., 5.] {
        let prediction = predict(
            &VisibleSpec {
                student_nu: Some(nu),
                ..VisibleSpec::default()
            },
            &Context::default(),
            &[Query::new(vec![0.])],
        );
        let law = prediction.continuous_law().unwrap();
        normalized(law);
        for x in [1., 2., 32., 1e4] {
            let p = law
                .log_weights
                .iter()
                .enumerate()
                .map(|(i, w)| w.exp() * numerics::tail(x / law.diag_var[i][0].sqrt(), law.dfs[i]))
                .sum::<f64>();
            let exact = numerics::tail(x, Some(nu));
            assert!(
                (p / exact - 1.).abs() < 0.04,
                "nu={nu} x={x} {p} vs {exact}"
            );
        }
    }
}

#[test]
fn discovery_priors_renormalize_when_ar_is_ineligible() {
    let spec = VisibleSpec {
        auto_discover: Some(true),
        ..VisibleSpec::default()
    };
    let pred = predict(&spec, &Context::default(), &[Query::new(vec![1.])]);
    let law = pred.continuous_law().unwrap();
    normalized(law);
    let sum = |xs: &[f64]| xs.iter().map(|x| x.exp()).sum::<f64>();
    near(sum(&law.log_weights[..3]), 0.35 / 0.9);
    near(sum(&law.log_weights[3..20]), 0.15 / 0.9);
    near(sum(&law.log_weights[20..]), 0.40 / 0.9);
}

#[test]
fn invalid_structures_and_missing_policy_are_rejected() {
    let c = Context {
        features: vec![vec![1.]],
        outcomes: vec![1.],
        ..Context::default()
    };
    let model = network(PfnMode::Learned).freeze().unwrap();
    for spec in [
        VisibleSpec {
            student_nu: Some(0.),
            ..VisibleSpec::default()
        },
        VisibleSpec {
            gp_kernel: Some(GpKernelSpec {
                kind: GpKernelKind::Rbf,
                length_scale: 0.,
                amplitude: 1.,
                noise_sd: 0.1,
            }),
            ..VisibleSpec::default()
        },
        VisibleSpec {
            effect_constraint: Some("invalid".into()),
            ..VisibleSpec::default()
        },
        VisibleSpec {
            effect_constraint: Some("positive_media".into()),
            ..VisibleSpec::default()
        },
    ] {
        assert!(model.condition(&c, &spec).is_err());
    }
    let s = VisibleSpec {
        effect_constraint: Some("positive_media".into()),
        latent: true,
        ..VisibleSpec::default()
    };
    let c = Context {
        lag_windows: vec![vec![vec![1., 1.]]],
        ..c
    };
    let cache = model.condition(&c, &s).unwrap();
    assert!(
        cache
            .predict(&[Query {
                lag_windows: vec![vec![1., 1.]],
                ..Query::new(vec![1.])
            }])
            .is_err()
    );
}
