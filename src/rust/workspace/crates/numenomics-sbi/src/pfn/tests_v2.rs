use super::*;
use numenomics_core::simd;
use numenomics_core::special::log_sum_exp;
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
    simd::dot(&law.factors[h][i], &law.factors[h][j]) + if i == j { law.diag_var[h][i] } else { 0. }
}

fn normalized(law: &EllipticalMixture) {
    near(log_sum_exp(&law.log_weights), 0.);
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
    let gp_start = 3 + 3 * 17;
    for scale in law.log_weights[3..gp_start].as_chunks::<17>().0 {
        near(sum(scale), 0.15 / (3. * 0.9));
    }
    near(sum(&law.log_weights[gp_start..]), 0.40 / 0.9);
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

/// Check every state row, not just the gate-averaged marginal. A continuous
/// square root can change basis, so compare the restricted scatter matrix.
fn restriction(full: &JointPrediction, subset: &JointPrediction, keep: &[usize]) {
    let (a, b) = (full.table(), subset.table());
    assert_eq!(a.gate_counts, b.gate_counts);
    assert_eq!(keep.len(), b.n_queries);
    let cells = |t: &PredictionTable, r: usize, j: usize| {
        let start = (r * t.n_queries + j) * t.n_cells;
        start..start + t.n_cells
    };
    let (p, q) = (
        full.continuous_law().unwrap(),
        subset.continuous_law().unwrap(),
    );
    assert_eq!(p.log_weights, q.log_weights);
    assert_eq!(p.dfs, q.dfs);
    for (j, &i) in keep.iter().enumerate() {
        assert_eq!(a.affine_shift[i].to_bits(), b.affine_shift[j].to_bits());
        assert_eq!(a.affine_scale[i].to_bits(), b.affine_scale[j].to_bits());
        for r in 0..a.n_states {
            assert_eq!(
                a.state_cell_counts[cells(a, r, i)],
                b.state_cell_counts[cells(b, r, j)]
            );
        }
        for h in 0..p.means.len() {
            assert_eq!(p.means[h][i].to_bits(), q.means[h][j].to_bits());
            for (k, &l) in keep.iter().enumerate() {
                near(scatter(p, h, i, l), scatter(q, h, j, k));
            }
        }
    }
}

#[test]
fn ar_reserves_early_lead_emissions_and_scales_known_noise_prior() {
    // The feature never appears in context. Its posterior thus equals its
    // prior, so scaling sigma alone must scale every centered beta node.
    let c = Context {
        features: vec![vec![0.]; 24],
        outcomes: (0..24).map(|i| (f64::from(i) * 0.6).sin()).collect(),
        ..Context::default()
    };
    let q = |lead, x| Query {
        timestamp: 23. + lead,
        ..Query::new(vec![x])
    };
    let queries = [q(1., 0.), q(2., 0.), q(7., 0.), q(1., 1.), q(1.5, 0.)];
    let spec = VisibleSpec {
        residual_ar1: true,
        known_noise_sd: Some(0.5),
        prior_mean: vec![0.75],
        prior_precision_diag: vec![4.],
        ..VisibleSpec::default()
    };
    let model = network(PfnMode::Analytic).freeze().unwrap();
    let fitted = model.condition(&c, &spec).unwrap();
    let joint = fitted.predict(&queries).unwrap();
    let table = joint.table();
    for row in table.state_cell_counts.chunks_exact(table.n_cells) {
        assert!(row.iter().filter(|&&mass| mass > 1).count() > 1);
    }
    restriction(
        &joint,
        &fitted.predict(&[q(7., 0.), q(1., 0.)]).unwrap(),
        &[2, 0],
    );
    let doubled = predict(
        &VisibleSpec {
            known_noise_sd: Some(1.),
            ..spec.clone()
        },
        &c,
        &queries,
    );
    let law = joint.continuous_law().unwrap();
    let other = doubled.continuous_law().unwrap();
    let scale = ResponseScale {
        shift: 0.,
        scale: 1.,
        unit_fallback: false,
    };
    let process = process::Process::fit(&c, &spec, model.config(), scale).unwrap();
    let forecasts = process.forecasts(&queries, false).unwrap();
    for (i, (a, b)) in law.means.iter().zip(&other.means).enumerate() {
        near(b[3] - b[0] - 0.75, 2. * (a[3] - a[0] - 0.75));
        let rho = scatter(law, i, 0, 1) / 0.25;
        let delta = 0.25 / (1. + rho.abs()).powi(2);
        for j in 0..queries.len() {
            let projection = process
                .project(
                    &process.designs[i],
                    &forecasts[i],
                    &queries,
                    j,
                    scale,
                    scale,
                    false,
                )
                .unwrap();
            let variance = projection.innovation_sd.powi(2);
            assert!(variance + 1e-14 >= delta);
            if j < 2 {
                near(variance, delta);
            }
        }
    }
    let latent = predict(
        &VisibleSpec {
            latent: true,
            ..spec
        },
        &c,
        &queries,
    );
    let latent = latent.continuous_law().unwrap();
    assert!(latent.factors.iter().flatten().all(Vec::is_empty));
    assert!(latent.diag_var.iter().flatten().all(|v| v.abs() <= 0.));
}

#[test]
fn clock_is_a_strict_context_lattice_and_excludes_explicit_time() {
    let mut c = Context {
        features: vec![
            vec![1., 2., 7., 3., 1.],
            vec![1., 0., 1., 1., 1.],
            vec![1., 1., 4., 1., 2.5],
            vec![1., 3., 10., 4., 4.],
        ],
        outcomes: vec![0.; 4],
        ..Context::default()
    };
    let geometry = gp::Geometry::discover(&c, 5).unwrap();
    assert_eq!(geometry.columns.len(), 4);
    assert_eq!(geometry.clocks.len(), 2);
    for clock in geometry.clocks {
        near(clock.value(&[1., 5., 16., 100., -1.]), 5.);
    }
    c.timestamps = vec![0., 1., 2., 3.];
    assert!(gp::Geometry::discover(&c, 5).unwrap().clocks.is_empty());
}

#[test]
fn scrambled_clock_preserves_ar_evidence_and_extrapolates_the_linear_covariate() {
    let mut rng = Substream::new(77, PhaseDomain::Pilot, 0, 0);
    let mut c = Context::default();
    let mut error = 0.;
    for i in 0..80 {
        let time = (f64::from(i) - 40.) / 20.;
        let x = rng.normal_f64();
        error = 0.9 * error + 0.25 * rng.normal_f64();
        c.features.push(vec![1., x, time]);
        c.outcomes.push(0.3 - 0.25 * time + 1.5 * x + error);
        c.rel_precision.push(1. + 0.1 * (time + 2.));
    }
    let spec = VisibleSpec {
        feature_dim: 3,
        auto_discover: Some(true),
        ..VisibleSpec::default()
    };
    let q = |x, time| Query::new(vec![1., x, time]);
    let queries = [q(5., 2.), q(-5., 2.), q(2., 2.25)];
    let model = network(PfnMode::Analytic).freeze().unwrap();
    let ordered = model
        .condition(&c, &spec)
        .unwrap()
        .predict(&queries)
        .unwrap();
    let permute = |i: usize| (i * 13 + 19) % 80;
    let scrambled = Context {
        features: (0..80).map(|i| c.features[permute(i)].clone()).collect(),
        outcomes: (0..80).map(|i| c.outcomes[permute(i)]).collect(),
        rel_precision: (0..80).map(|i| c.rel_precision[permute(i)]).collect(),
        timestamps: vec![0.; 80],
        ..Context::default()
    };
    let cache = model.condition(&scrambled, &spec).unwrap();
    let pred = cache.predict(&queries).unwrap();
    assert_eq!(ordered.table(), pred.table());
    assert_eq!(ordered.continuous_law(), pred.continuous_law());
    let law = pred.continuous_law().unwrap();
    normalized(law);
    let ar_mass: f64 = law.log_weights.iter().rev().take(6).map(|w| w.exp()).sum();
    assert!(ar_mass > 0.7, "temporal mass {ar_mass}");
    let slope = (pred.table().affine_shift[0] - pred.table().affine_shift[1]) / 10.;
    assert!((slope - 1.5).abs() < 0.2, "shifted slope {slope}");
    restriction(
        &pred,
        &cache.predict(&[q(2., 2.25), q(5., 2.)]).unwrap(),
        &[2, 0],
    );
}

#[test]
fn student_scale_evidence_detects_signed_slopes_bowls_and_constant_noise() {
    let spec = VisibleSpec {
        feature_dim: 2,
        auto_discover: Some(true),
        ..VisibleSpec::default()
    };
    let q = |x, rel_precision| Query {
        rel_precision,
        ..Query::new(vec![1., x])
    };
    let queries = [q(-2., 1.), q(0., 1.), q(2., 1.), q(2., 4.)];
    let model = network(PfnMode::Analytic).freeze().unwrap();
    // A deterministic stratified t3 sample. Reuse its quantiles at every
    // input so the constant-scale control has no accidental scale trend.
    let errors: Vec<_> = (0..16)
        .map(|i| {
            let p = (f64::from(i) + 0.5) / 16.;
            let (mut lo, mut hi) = (0_f64, 10_f64);
            for _ in 0..50 {
                let mid = lo.midpoint(hi);
                if numerics::tail(mid, Some(3.)) > p.min(1. - p) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            if p < 0.5 { -lo } else { lo }
        })
        .collect();
    for (b, d) in [(0.8, 0.), (-0.8, 0.), (0., 0.4), (0., 0.)] {
        let mut c = Context::default();
        for i in -2..=2 {
            let x = f64::from(i);
            let z = 3. * (x / (3. * 2f64.sqrt())).tanh();
            let scale = (b * z + d * (z * z - 1.)).exp();
            for w in [1_f64, 4.] {
                for &e in &errors {
                    c.features.push(vec![1., x]);
                    c.rel_precision.push(w);
                    c.outcomes.push(0.5 * x + scale * e / w.sqrt());
                }
            }
        }
        let cache = model.condition(&c, &spec).unwrap();
        let pred = cache.predict(&queries).unwrap();
        let law = pred.continuous_law().unwrap();
        normalized(law);
        let student_end = 3 + 17 * (cache.banks().len() - 3);
        let student_mass: f64 = law.log_weights[3..student_end]
            .iter()
            .map(|w| w.exp())
            .sum();
        if b.abs() + d > 0. {
            assert!(
                student_mass > 0.95,
                "Student mass {student_mass}, b={b}, d={d}"
            );
        }
        let noise = |j| {
            (3..student_end)
                .map(|h| law.log_weights[h].exp() * law.diag_var[h][j])
                .sum::<f64>()
        };
        near(noise(2), 4. * noise(3));
        if b > 0. {
            assert!(noise(2) > 10. * noise(0));
        } else if b < 0. {
            assert!(noise(0) > 10. * noise(2));
        } else if d > 0. {
            assert!(noise(0).min(noise(2)) > 2. * noise(1));
        } else {
            assert!(
                (noise(0) / noise(1) - 1.).abs() < 0.05,
                "edge={}, center={}, sd={:?}",
                noise(0),
                noise(1),
                pred.table().affine_scale
            );
            near(noise(0), noise(2));
            let sd = &pred.table().affine_scale;
            assert!((sd[0] / sd[1] - 1.).abs() < 0.05);
        }
        restriction(
            &pred,
            &cache.predict(&[q(2., 4.), q(-2., 1.)]).unwrap(),
            &[3, 0],
        );
    }
}

#[test]
fn polynomial_gp_extrapolates_and_duplicate_latent_sites_are_exact_atoms() {
    let mut c = Context::default();
    for i in 0..25 {
        let x = (f64::from(i) - 12.) / 6.;
        c.features.push(vec![1., x]);
        c.outcomes.push(x * x + 0.25 * x.sin());
    }
    let spec = VisibleSpec {
        feature_dim: 2,
        auto_discover: Some(true),
        latent: true,
        ..VisibleSpec::default()
    };
    let q = |x| Query::new(vec![1., x]);
    let pred = predict(&spec, &c, &[q(3.), q(0.5), q(3.)]);
    let law = pred.continuous_law().unwrap();
    normalized(law);
    let polynomial_mass: f64 = law.log_weights[21..57]
        .iter()
        .skip(1)
        .step_by(2)
        .map(|w| w.exp())
        .sum();
    assert!(polynomial_mass > 0.5, "polynomial mass {polynomial_mass}");
    assert!((pred.table().affine_shift[0] - 9.).abs() < 1.);
    for h in 0..law.log_weights.len() {
        assert_eq!(law.means[h][0].to_bits(), law.means[h][2].to_bits());
        assert_eq!(law.factors[h][0], law.factors[h][2]);
        assert_eq!(law.diag_var[h], [0.; 3]);
    }
    restriction(&pred, &predict(&spec, &c, &[q(0.5), q(3.)]), &[1, 2]);
}

#[test]
fn psd_checks_negative_pivots_null_rows_and_exact_repetitions() {
    let factor = |a: [[f64; 2]; 2]| numerics::psd_factor(|i, j| a[i][j], 2);
    assert!(factor([[1., 0.], [0., -0.01]]).is_err());
    assert!(factor([[1., 2.], [2., 1.]]).is_err());
    assert!(factor([[0., 0.01], [0.01, 1.]]).is_err());
    assert!(factor([[1e-20, 0.], [0., -1e-23]]).is_err());
    assert!(factor([[1., 0.], [0., -f64::EPSILON]]).is_ok());
    let rows = factor([[0.7; 2]; 2]).unwrap();
    assert_eq!(rows[0], rows[1]);
}

#[test]
fn unseen_group_intercepts_are_shared_only_within_the_same_id() {
    let c = Context {
        features: vec![vec![0.]; 4],
        outcomes: vec![1., 1.1, -1.1, -1.],
        group_ids: vec![1, 1, 3, 3],
        ..Context::default()
    };
    let q = |group_id| Query {
        group_id,
        ..Query::new(vec![0.])
    };
    let s = VisibleSpec {
        latent: true,
        ..VisibleSpec::default()
    };
    let pred = predict(&s, &c, &[q(11), q(4), q(11), q(1)]);
    let law = pred.continuous_law().unwrap();
    for h in 0..law.log_weights.len() {
        let var = scatter(law, h, 0, 0);
        assert!(var > 0.);
        near(scatter(law, h, 1, 1), var);
        near(scatter(law, h, 0, 2), var);
        near(scatter(law, h, 0, 1), 0.);
        near(scatter(law, h, 1, 3), 0.);
    }
    restriction(&pred, &predict(&s, &c, &[q(1), q(11)]), &[3, 2]);
}

#[test]
fn gp_dense_grid_and_noiseless_context_sites_remain_projective() {
    let c = Context {
        features: (0..24).map(|i| vec![f64::from(i) / 10.]).collect(),
        outcomes: (0..24).map(|i| (f64::from(i) / 10.).sin()).collect(),
        ..Context::default()
    };
    let grid: Vec<_> = (0..25)
        .map(|i| Query::new(vec![2. + f64::from(i) / 50.]))
        .collect();
    for spec in [
        VisibleSpec {
            auto_discover: Some(true),
            latent: true,
            ..VisibleSpec::default()
        },
        VisibleSpec {
            gp_kernel: Some(GpKernelSpec {
                kind: GpKernelKind::Matern32,
                length_scale: 1.,
                amplitude: 1.,
                noise_sd: 0.,
            }),
            latent: true,
            ..VisibleSpec::default()
        },
    ] {
        let pred = predict(&spec, &c, &grid);
        restriction(
            &pred,
            &predict(&spec, &c, &[grid[2].clone(), grid[0].clone()]),
            &[2, 0],
        );
        if spec.gp_kernel.is_some() {
            near(scatter(pred.continuous_law().unwrap(), 0, 0, 0), 0.);
        }
    }
}

#[test]
fn latent_discovery_preserves_heteroscedastic_context_weights_and_means() {
    let mut c = Context::default();
    for i in 0..32 {
        let x = -2. + 4. * f64::from(i) / 31.;
        let sd = (0.85 * x).exp();
        let shock = if i % 7 == 0 {
            2.6
        } else {
            (f64::from(i) * 1.3).sin()
        };
        c.features.push(vec![1., x]);
        c.outcomes.push(1.25 * x - 0.4 + sd * shock);
    }
    let queries = [Query::new(vec![1., -1.5]), Query::new(vec![1., 1.5])];
    let obs_spec = VisibleSpec {
        feature_dim: 2,
        auto_discover: Some(true),
        latent: false,
        ..VisibleSpec::default()
    };
    let lat_spec = VisibleSpec {
        latent: true,
        ..obs_spec.clone()
    };
    let model = network(PfnMode::Analytic).freeze().unwrap();
    let scale = ResponseScale {
        shift: 0.,
        scale: 1.,
        unit_fallback: false,
    };
    let obs_proc = process::Process::fit(&c, &obs_spec, model.config(), scale).unwrap();
    let lat_proc = process::Process::fit(&c, &lat_spec, model.config(), scale).unwrap();
    let obs_forecasts = obs_proc.forecasts(&queries, false).unwrap();
    let lat_forecasts = lat_proc.forecasts(&queries, true).unwrap();
    assert_eq!(obs_forecasts.len(), lat_forecasts.len());
    for (a, b) in obs_forecasts.iter().zip(&lat_forecasts) {
        near(a.part.log_weight, b.part.log_weight);
        for j in 0..queries.len() {
            near(a.part.mean[j], b.part.mean[j]);
            assert_eq!(b.part.diag_var[j], 0.);
        }
    }
    let obs_pred = model
        .condition(&c, &obs_spec)
        .unwrap()
        .predict(&queries)
        .unwrap();
    let lat_pred = model
        .condition(&c, &lat_spec)
        .unwrap()
        .predict(&queries)
        .unwrap();
    let obs_law = obs_pred.continuous_law().unwrap();
    let lat_law = lat_pred.continuous_law().unwrap();
    let mix_mean = |law: &EllipticalMixture, j: usize| -> f64 {
        law.log_weights
            .iter()
            .zip(&law.means)
            .map(|(w, m)| w.exp() * m[j])
            .sum()
    };
    for j in 0..queries.len() {
        near(mix_mean(obs_law, j), mix_mean(lat_law, j));
    }
}
