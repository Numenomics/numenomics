use super::*;
use numenomics_core::simd;
use std::f64::consts::PI;

fn close(x: f64, y: f64, tolerance: f64) {
    assert!(
        (x - y).abs() < tolerance,
        "{x} vs {y}, error {}",
        (x - y).abs()
    );
}

fn frozen(states: usize) -> FrozenPfn {
    let mut rng = Substream::new(1, PhaseDomain::Pilot, 0, 0);
    let cfg = PfnConfig {
        n_states: states,
        ..PfnConfig::default()
    };
    DeFinettiEpistemicPFN::new(cfg, &mut rng)
        .unwrap()
        .freeze()
        .unwrap()
}

#[test]
fn directional_derivatives_include_block_normalization() {
    let mut rng = Substream::new(21, PhaseDomain::Pilot, 0, 0);
    for diagonal in [false, true] {
        for _ in 0..50 {
            let mut sample = |n| (0..n).map(|_| rng.normal_f64()).collect::<Vec<_>>();
            let gate = sample(3);
            let head = sample(3 * 4 * 5);
            let cells = [2, 4, 0, 1];
            let mut dg = gate.clone();
            let mut dh = head.clone();
            model::loss_grad(&mut dg, &mut dh, &cells, diagonal).unwrap();
            for gates in [true, false] {
                let vg = if gates { sample(3) } else { vec![0.; 3] };
                let vh = if gates { vec![0.; 60] } else { sample(60) };
                let loss = |eps: f64| {
                    let step = |x: &[f64], v: &[f64]| {
                        x.iter()
                            .zip(v)
                            .map(|(a, b)| a + eps * b)
                            .collect::<Vec<_>>()
                    };
                    model::loss_grad(
                        &mut step(&gate, &vg),
                        &mut step(&head, &vh),
                        &cells,
                        diagonal,
                    )
                    .unwrap()
                };
                let delta = 1e-5;
                close(
                    (loss(delta) - loss(-delta)) / (2. * delta),
                    simd::dot(&dg, &vg) + simd::dot(&dh, &vh),
                    1e-7,
                );
            }
        }
    }
}

#[test]
fn weighted_evidence_and_future_noise_match_direct_student_and_gaussian() {
    // One coefficient, observations [1,3], weights [1,4], P0=2.
    // Observation-space covariance factor [[1.5,.5],[.5,.75]].
    let c = Context {
        features: vec![vec![1.]; 2],
        outcomes: vec![1., 3.],
        rel_precision: vec![1., 4.],
        ..Context::default()
    };
    let model = frozen(2);
    for sd in [None, Some(0.7_f64)] {
        let s = VisibleSpec {
            prior_precision_diag: vec![2.],
            known_noise_sd: sd,
            ..VisibleSpec::default()
        };
        let cache = model.condition(&c, &s).unwrap();
        let posterior = &cache.banks()[0];
        let det = 1.5_f64 * 0.75 - 0.25;
        let mahal = (0.75 - 3. + 13.5) / det;
        let b = 1. + mahal / 2.;
        let expected = sd.map_or_else(
            || {
                // Bivariate Student, df=4, scatter factor C/2.
                -(PI * det.sqrt()).ln() - 3. * b.ln()
            },
            |v| -(2. * PI * v * v * det.sqrt()).ln() - mahal / (2. * v * v),
        );
        close(posterior.log_evidence, expected, 1e-12);
        close(posterior.mean[0], 13. / 7., 1e-13);
        close(posterior.shape, 3., 1e-14);
        close(posterior.scale, b, 1e-13);
        let prediction = posterior.predictive(&[2.], 0.5).unwrap();
        let factor = 2. + 4. / 7.;
        close(prediction.location, 26. / 7., 1e-13);
        close(
            prediction.scale.powi(2),
            sd.map_or(b / 3., |v| v * v) * factor,
            1e-12,
        );
        close(
            prediction.variance.unwrap(),
            sd.map_or(b / 2., |v| v * v) * factor,
            1e-12,
        );
        assert_eq!(prediction.degrees_of_freedom, sd.is_none().then_some(6.));
        let mut rng = Substream::new(17, PhaseDomain::Pilot, 0, 0);
        let analytic_net = DeFinettiEpistemicPFN::new(
            PfnConfig {
                n_states: 2,
                mode: PfnMode::Analytic,
                ..PfnConfig::default()
            },
            &mut rng,
        )
        .unwrap()
        .freeze()
        .unwrap();
        let queries = [Query::new(vec![0.02]), Query::new(vec![0.])];
        let noisy = analytic_net
            .condition(&c, &s)
            .unwrap()
            .predict(&queries)
            .unwrap();
        let contrast = analytic_net
            .condition(&c, &VisibleSpec { latent: true, ..s })
            .unwrap()
            .predict(&queries)
            .unwrap();
        assert!(!contrast.table().unit_fallback || contrast.table().affine_scale[1] < 1e-4);
        let noisy_var = noisy.linear_moments(&[1., 0.]).unwrap().variance.unwrap();
        let latent_var = contrast
            .linear_moments(&[1., 0.])
            .unwrap()
            .variance
            .unwrap();
        assert!(latent_var < noisy_var * 1e-2);
    }
}

#[test]
fn signed_influence_full_rank_and_discarded_covariance() {
    let mut task = synthetic::nig(77);
    task.spec.prior_mean = vec![0.4, -1., 2., 0.];
    for states in [1, 2, 4, 8, 12] {
        let net = frozen(states);
        let cache = net.condition(&task.context, &task.spec).unwrap();
        let bank = &cache.banks()[0];
        let s = cache.response_scale();
        let mut white = vec![];
        let mut nodes = vec![];
        let mut residual = vec![];
        let kappa = bank.scale / (bank.shape - 1.);
        for (j, q) in task.queries.iter().enumerate() {
            let analytic = bank.predictive(&q.features, q.rel_precision).unwrap();
            let projection = bank.project(&task.queries, j, s, s, false).unwrap();
            let mut offsets = vec![];
            for r in 0..states {
                let (token, loc) = projection.node(&bank.gate(r).0, r);
                close(
                    token[GATE_WIDTH + 13] * s.scale
                        + simd::dot(&task.spec.prior_mean, &q.features),
                    analytic.location,
                    1e-11,
                );
                offsets.push(s.restore(loc).unwrap() - analytic.location);
            }
            close(offsets.iter().sum::<f64>(), 0., 1e-12);
            let between = simd::dot(&offsets, &offsets) / states as f64;
            close(
                between + (projection.innovation_sd * s.scale).powi(2),
                analytic.variance.unwrap(),
                1e-11,
            );
            residual.push(
                (kappa * simd::dot(&analytic.whitened, &analytic.whitened) - between).max(0.),
            );
            nodes.push(offsets);
            white.push(analytic.whitened);
        }
        for (j, a) in nodes.iter().enumerate() {
            for (i, b) in nodes.iter().enumerate() {
                let diff = (simd::dot(a, b) / states as f64
                    - kappa * simd::dot(&white[j], &white[i]))
                .abs();
                assert!(diff <= (residual[i] * residual[j]).sqrt() + 1e-12);
                if states >= 8 {
                    assert!(diff < 1e-12);
                }
            }
        }
    }
}

#[test]
fn qr_fallback_full_prior_and_bad_inputs() {
    let net = frozen(4);
    let mut s = VisibleSpec {
        feature_dim: 2,
        prior_precision_full: Some(vec![vec![2., 1.], vec![1., 2.]]),
        ..VisibleSpec::default()
    };
    let mut c = Context {
        features: vec![vec![1e8, 1e8]],
        outcomes: vec![1.],
        ..Context::default()
    };
    let cache = net.condition(&c, &s).unwrap();
    let bank = &cache.banks()[0];
    close(
        bank.predictive(&[1e8, 1e8], 1.).unwrap().location,
        1.,
        1e-10,
    );
    close(
        bank.predictive(&[1., -1.], 1.)
            .unwrap()
            .whitened
            .iter()
            .map(|x| x * x)
            .sum(),
        2.,
        1e-6,
    );
    s.prior_precision_full = Some(vec![vec![1., 2.], vec![2., 1.]]);
    assert!(net.condition(&c, &s).is_err());
    s.prior_precision_full = None;
    c.outcomes[0] = f64::NAN;
    assert!(net.condition(&c, &s).is_err());
    c.outcomes.clear();
    assert!(net.condition(&c, &s).is_err());
    assert!(!pfn_kernels::context_key(2, 2, 2, 5));
    assert!(attention_keys(0, 0, 2).next().is_none());
    assert!(attention_keys(1, 3, 2).eq(0..3));
    assert!(attention_keys(2, 3, 2).next().is_none());
}

#[test]
fn context_scale_extremes_and_affine_pushforward() {
    let net = frozen(2);
    let no_scale = VisibleSpec {
        prior_scale: None,
        ..VisibleSpec::default()
    };
    assert!(ResponseScale::fit(&[], &no_scale).is_err());
    let fallback = ResponseScale::fit(&[9., 9.], &no_scale).unwrap();
    assert!(fallback.unit_fallback);
    close(fallback.scale, 1., 1e-15);
    let spec = VisibleSpec::default();
    let extreme = ResponseScale::fit(&[-1e250, 1e250], &spec).unwrap();
    close(extreme.standardize(1e250).unwrap(), 1., 1e-14);
    for outcomes in [vec![], vec![3., 3.], vec![-2., 0., 1., 5.]] {
        let mut context = Context {
            features: vec![vec![1.]; outcomes.len()],
            outcomes,
            ..Context::default()
        };
        let queries = [Query::new(vec![1.])];
        let original = net
            .condition(&context, &spec)
            .unwrap()
            .predict(&queries)
            .unwrap();
        for y in &mut context.outcomes {
            *y = 16. + 4. * *y;
        }
        let shifted = VisibleSpec {
            prior_mean: vec![16.],
            prior_center: 16.,
            prior_scale: Some(4.),
            nig_b0: 16.,
            ..spec.clone()
        };
        let transformed = net
            .condition(&context, &shifted)
            .unwrap()
            .predict(&queries)
            .unwrap();
        let a = original.marginal(0).unwrap();
        let b = transformed.marginal(0).unwrap();
        assert_eq!(a.counts(), b.counts());
        close(
            b.log_prob(21.).unwrap(),
            a.log_prob(1.25).unwrap() - 4f64.ln(),
            1e-12,
        );
        close(
            b.quantile(0.87).unwrap(),
            16. + 4. * a.quantile(0.87).unwrap(),
            1e-12,
        );
        close(b.crps(21.).unwrap(), 4. * a.crps(1.25).unwrap(), 1e-12);
    }
}

fn table(grid: Grid, gate_counts: Vec<u64>, counts: Vec<u64>, m: usize) -> JointPrediction {
    JointPrediction::from_table(PredictionTable {
        dyadic_m: DYADIC_M,
        n_states: gate_counts.len(),
        n_queries: m,
        n_cells: grid.cells(),
        gate_counts,
        state_cell_counts: counts,
        affine_shift: vec![0.; m],
        affine_scale: vec![1.; m],
        grid,
        unit_fallback: false,
    })
    .unwrap()
}

// Composite Simpson rule with the jumps and knots split out. The infinite
// wings use distance t/(1-t), including the limiting integrand at t=1.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    let n = 2048;
    let h = (b - a) / f64::from(n);
    let sum: f64 = (1..n)
        .map(|i| (if i % 2 == 0 { 2. } else { 4. }) * f(a + f64::from(i) * h))
        .sum();
    (f(a) + f(b) + sum) * h / 3.
}

fn integral(m: &Marginal<'_>, knots: &[f64], y: f64) -> f64 {
    let mut split = knots.to_vec();
    split.push(y);
    split.sort_by(f64::total_cmp);
    let mut value = 0.;
    for piece in split.windows(2) {
        let indicator = f64::from(piece[0] >= y);
        value += simpson(
            |x| (m.cdf(x).unwrap() - indicator).powi(2),
            piece[0],
            piece[1],
        );
    }
    for (boundary, sign) in [(split[0], -1.), (split[split.len() - 1], 1.)] {
        value += simpson(
            |t| {
                if t >= 1. {
                    0.
                } else {
                    let x = boundary + sign * t / (1. - t);
                    ((m.cdf(x).unwrap() - f64::from(sign > 0.)) / (1. - t)).powi(2)
                }
            },
            0.,
            1.,
        );
    }
    value
}

#[test]
fn nonuniform_bars_knots_wings_crps_and_quantiles() {
    let knots = vec![-2.5, -1., -0.1, 0.5, 3.];
    for nu in [2, 3, 4] {
        let grid = Grid {
            response_kind: ResponseKind::Continuous,
            grid_edges: knots.clone(),
            tail_lambda_left: 0.7,
            tail_lambda_right: 2.4,
            tail_nu_left: nu,
            tail_nu_right: 3,
        };
        let law = table(
            grid,
            vec![DYADIC_M],
            [2, 1, 2, 4, 4, 3].map(|n| n * (DYADIC_M / 16)).to_vec(),
            1,
        );
        assert_eq!(
            law.linear_moments(&[1.]).unwrap().variance.is_some(),
            nu > 2
        );
        let m = law.marginal(0).unwrap();
        let mut cumulative = 0;
        for (&k, &mass) in knots.iter().zip(m.counts()) {
            cumulative += mass;
            let p = cumulative as f64 / (M * M);
            close(m.quantile(p).unwrap(), k, 1e-12);
            for x in [k.next_down(), k, k.next_up()] {
                close(m.cdf(x).unwrap(), p, 1e-12);
            }
        }
        for p in [1e-13, 1e-7, 0.01, 0.125, 0.3, 0.7, 0.8125, 0.96, 1. - 1e-12] {
            close(m.cdf(m.quantile(p).unwrap()).unwrap(), p, 1e-12);
        }
        for y in knots.iter().copied().chain([-10., -0.8, 1.2, 9.]) {
            close(m.crps(y).unwrap(), integral(&m, &knots, y), 2e-10);
        }
        assert!(m.quantile(0.).unwrap().is_infinite());
        assert!(m.quantile(1.).unwrap().is_infinite());
        close(m.log_prob(-1.).unwrap(), (2_f64 / 16. / 0.9).ln(), 1e-13);
        close(
            m.log_prob(3.).unwrap(),
            (3_f64 / 16. * 3. / 2.4).ln(),
            1e-13,
        );
    }
}

#[test]
fn ticket_invariants_and_malformed_tables() {
    assert_eq!(anchor(&[0, DYADIC_M]).unwrap(), [DYADIC_M]);
    assert_eq!(
        anchor(&[0, 0, 0, DYADIC_M, DYADIC_M]).unwrap(),
        [1, 1, DYADIC_M - 3, 1]
    );
    for bad in [
        &[][..],
        &[0],
        &[1, DYADIC_M],
        &[0, 4],
        &[0, 4, 3, DYADIC_M],
        &[0, u64::MAX, DYADIC_M],
    ] {
        assert!(anchor(bad).is_err());
    }
    for i in [0, 1, 7, DYADIC_M - 1, DYADIC_M] {
        assert_eq!(pfn_kernels::positive_endpoint(i, DYADIC_M, 43), i);
    }
    assert_eq!(pfn_kernels::positive_endpoint(1, 0, 0), DYADIC_M + 1);
    assert!(!pfn_kernels::owns_ticket(1, 2, 2));
    assert!(pfn_kernels::owns_ticket(2, 3, 2));
    let grid = PfnConfig::default().grid(ResponseKind::Bernoulli);
    let law = table(
        grid,
        vec![1, DYADIC_M - 1],
        vec![3, DYADIC_M - 3, 2, DYADIC_M - 2],
        1,
    );
    let m = law.marginal(0).unwrap();
    assert_eq!(m.counts()[0], 2 * DYADIC_M + 1);
    assert_eq!(checked_sum(m.counts()), Some(DYADIC_M.pow(2)));
    let mut broken = law.table().clone();
    broken.state_cell_counts[0] = u64::MAX;
    assert!(JointPrediction::from_table(broken).is_err());
    let mut broken = law.table().clone();
    broken.n_queries = usize::MAX;
    assert!(JointPrediction::from_table(broken).is_err());
}

#[test]
fn exact_transport_and_binary_pair_gain() {
    assert_eq!(
        transport(&[2, 4, 8, 2], &[-1., 1.], 1., 16).unwrap(),
        [vec![3, 7, 5, 1], vec![1, 1, 11, 3]]
    );
    let mut rng = Substream::new(415, PhaseDomain::Pilot, 0, 0);
    for _ in 0..100 {
        let d = quantize(&(0..34).map(|_| rng.uniform_f64()).collect::<Vec<_>>()).unwrap();
        let scores: Vec<_> = (0..8).map(|_| rng.normal_f64()).collect();
        for rho in [0., 0.125, 0.5, 1.] {
            let rows = balanced_coupling_table(&d, &scores, rho).unwrap();
            for row in &rows {
                assert_eq!(checked_sum(row), Some(DYADIC_M));
                assert!(!row.contains(&0));
            }
            for (i, &v) in d.iter().enumerate() {
                assert_eq!(rows.iter().map(|row| row[i]).sum::<u64>(), 8 * v);
            }
        }
    }
    let binary = |rho, reverse| {
        let first = transport(&[8, 8], &[-1., 1.], rho, 16).unwrap();
        let second = transport(
            &[8, 8],
            if reverse { &[1., -1.] } else { &[-1., 1.] },
            rho,
            16,
        )
        .unwrap();
        let counts = first
            .iter()
            .zip(&second)
            .flat_map(|(a, b)| a.iter().chain(b))
            .map(|&v| v * (DYADIC_M / 16))
            .collect();
        table(
            PfnConfig::default().grid(ResponseKind::Bernoulli),
            vec![DYADIC_M / 2; 2],
            counts,
            2,
        )
    };
    let aligned = binary(1., false);
    let reversed = binary(1., true);
    let independent = binary(0., false);
    let mut gain = 0.;
    let mut wrong = 0.;
    for (y, n) in [
        ([0., 0.], 113.),
        ([0., 1.], 15.),
        ([1., 0.], 15.),
        ([1., 1.], 113.),
    ] {
        let truth = aligned.log_prob(&y).unwrap();
        close(truth.exp(), n / 256., 1e-14);
        gain += n / 256. * (truth - independent.log_prob(&y).unwrap());
        wrong += n / 256. * (truth - reversed.log_prob(&y).unwrap());
    }
    close(gain, 0.331_863_608_3, 5e-11);
    assert!(wrong > gain);
    for (law, covariance) in [
        (&aligned, 49. / 256.),
        (&independent, 0.),
        (&reversed, -49. / 256.),
    ] {
        for j in 0..2 {
            let m = law.marginal(j).unwrap();
            assert_eq!(m.counts(), [DYADIC_M.pow(2) / 2; 2]);
            close(m.crps(1.).unwrap(), 0.25, 1e-13);
            close(m.cdf(0.).unwrap(), 0.5, 1e-13);
            close(m.quantile(0.5).unwrap(), 0., 1e-13);
        }
        let sum = law.linear_moments(&[1., 1.]).unwrap();
        close(sum.mean, 1., 1e-13);
        close(sum.variance.unwrap(), 0.5 + 2. * covariance, 1e-13);
        close(
            law.linear_moments(&[1., -1.]).unwrap().variance.unwrap(),
            0.5 - 2. * covariance,
            1e-13,
        );
    }
}

#[test]
fn dyadic_trajectory_ranks_allow_ties_and_accept_all() {
    for n in [1, 2, 29, 1000, 4_294_967_295] {
        for a in [1, 2, 15, DYADIC_M / 2, DYADIC_M - 1] {
            assert_eq!(
                pfn_kernels::conformal_rank(n, a),
                ((n + 1) * (DYADIC_M - a)).div_ceil(DYADIC_M)
            );
        }
    }
    for (n, a) in [(0, 1), (1, 0), (1, DYADIC_M), (1 << 32, 1)] {
        assert_eq!(pfn_kernels::conformal_rank(n, a), 0);
    }
    let scores = [1., 2., 2., 4., 5.];
    let cal = TrajectoryCalibrator::fit(&scores, 0.5).unwrap();
    assert_eq!(cal.rank, 3);
    assert!(cal.accepts(2.));
    assert!(!cal.accepts(2.1));
    for level in [0., 0.5 / M, 0.01] {
        assert!(
            TrajectoryCalibrator::fit(&scores, level)
                .unwrap()
                .accepts(1e99)
        );
    }
    assert!(TrajectoryCalibrator::fit(&[f64::NAN], 0.2).is_err());
    assert!(TrajectoryCalibrator::fit(&[], 0.1).is_err());
    let law = table(
        PfnConfig::default().grid(ResponseKind::Bernoulli),
        vec![DYADIC_M],
        vec![DYADIC_M / 2; 4],
        2,
    );
    close(
        TrajectoryCalibrator::score(&law, &[0., 1.], 0.1).unwrap(),
        0.,
        1e-15,
    );
}

#[test]
fn finite_event_certificates_do_not_trust_external_sums_or_binding() {
    use PfnCertResult::{
        InsufficientBound, InvalidWitness, UnsupportedScale, VerifiedFiniteEvents,
    };
    let witness = FiniteEventWitness {
        binding: "coins/110/01",
        indices: &[0, 1],
        target: &[3, 5],
        released: &[7, 9],
        target_total: 8,
        released_total: 16,
    };
    let check = |w: &FiniteEventWitness<'_>, tol, bounds| {
        verify_finite_events("coins/110/01", w.target, w.released, w, tol, bounds)
    };
    assert_eq!(check(&witness, (1, 16), None), VerifiedFiniteEvents);
    assert_eq!(check(&witness, (1, 17), None), InsufficientBound);
    assert_eq!(check(&witness, (1, 0), None), InvalidWitness);
    assert_eq!(
        verify_finite_events("stale", &[3, 5], &[7, 9], &witness, (1, 16), None),
        InvalidWitness
    );
    assert_eq!(
        verify_finite_events(witness.binding, &[5, 3], &[7, 9], &witness, (1, 16), None),
        InvalidWitness
    );
    let bounds = |lower, upper| {
        Some(EvidenceBounds {
            retained_lower: lower,
            omitted_upper: upper,
        })
    };
    assert_eq!(check(&witness, (1, 16), bounds(1, 0)), VerifiedFiniteEvents);
    assert_eq!(check(&witness, (1, 16), bounds(0, 0)), InvalidWitness);
    assert_eq!(
        check(&witness, (17, 32), bounds(1, 1)),
        VerifiedFiniteEvents
    );
    assert_eq!(check(&witness, (1, 2), bounds(1, 1)), InsufficientBound);
    for indices in [&[0, 0][..], &[0], &[1, 0]] {
        assert_eq!(
            check(&FiniteEventWitness { indices, ..witness }, (1, 16), None),
            InvalidWitness
        );
    }
    let scaled = FiniteEventWitness {
        released: &[7 * DYADIC_M, 9 * DYADIC_M],
        released_total: 16 * DYADIC_M,
        ..witness
    };
    assert_eq!(check(&scaled, (1, 16), None), VerifiedFiniteEvents);
    let large = [1, DYADIC_M.pow(2) - 1];
    let prime = FiniteEventWitness {
        released: &large,
        released_total: DYADIC_M.pow(2),
        ..witness
    };
    assert_eq!(check(&prime, (1, 16), None), UnsupportedScale);
    let forged = FiniteEventWitness {
        target: &[u64::MAX, 9],
        ..witness
    };
    assert_eq!(check(&forged, (1, 16), None), InvalidWitness);
    let max = 2 * DYADIC_M.pow(2);
    assert_eq!(pfn_kernels::tv_term(9, 7, 8, 16), max + 1);
    assert!(pfn_kernels::tv_accept(
        max, DYADIC_M, DYADIC_M, 32767, 32767
    ));
    assert!(!pfn_kernels::tv_accept(
        max + 1,
        DYADIC_M,
        DYADIC_M,
        32767,
        32767
    ));
}
