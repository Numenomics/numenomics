//! End-to-end tests through the deprecated legacy `pfn` public Rust API.
#![allow(deprecated)]

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_sbi::pfn::{
    Context, DYADIC_M, DeFinettiEpistemicPFN, FrozenPfn, JointPrediction, PfnConfig, PfnMode,
    Query, ResponseKind, TrainingTask, VisibleSpec, synthetic,
};

fn model(mode: PfnMode, states: usize, seed: u64) -> DeFinettiEpistemicPFN {
    let config = PfnConfig {
        mode,
        n_states: states,
        n_interior_bars: 12,
        hidden_dim: 12,
        lr: 0.009,
        ..PfnConfig::default()
    };
    DeFinettiEpistemicPFN::new(config, &mut Substream::new(seed, PhaseDomain::Pilot, 0, 0)).unwrap()
}

fn predict(frozen: &FrozenPfn, task: &TrainingTask) -> JointPrediction {
    frozen
        .condition(&task.context, &task.spec)
        .unwrap()
        .predict(&task.queries)
        .unwrap()
}

// One latent fair sign per task. The context is a less reliable measurement
// of that sign than the repeated held-out measurements.
fn coins(seed: u64) -> TrainingTask {
    let mut rng = Substream::new(seed, PhaseDomain::Production, 1, 0);
    let sign = rng.uniform_f64() < 0.5;
    let mut coin = |reliability: f64| f64::from((rng.uniform_f64() < reliability) == sign);
    let context = Context {
        features: vec![vec![0.4]],
        outcomes: vec![coin(0.85)],
        ..Context::default()
    };
    TrainingTask {
        spec: VisibleSpec {
            response_kind: ResponseKind::Bernoulli,
            ..VisibleSpec::default()
        },
        context,
        queries: vec![Query::new(vec![1.]); 6],
        outcomes: (0..6).map(|_| coin(0.95)).collect(),
    }
}

fn train(mode: PfnMode, seed: u64) -> FrozenPfn {
    let mut net = model(mode, 2, seed);
    let mut state = net.training_state();
    for step in 0..128 {
        let tasks: Vec<_> = (0..16).map(|i| coins(step * 16 + i)).collect();
        let report = net.train_batch(&tasks, &mut state).unwrap();
        assert_eq!(report.total_steps, step + 1);
        assert!(report.mean_loss.is_finite());
    }
    net.freeze().unwrap()
}

fn prior_joint(y: &[f64]) -> f64 {
    let path = |p: f64| {
        y.iter()
            .map(|&v| if v == 0. { 1. - p } else { p })
            .product::<f64>()
    };
    path(0.95).midpoint(path(0.05)).ln()
}

#[test]
fn shared_coin_meta_training_beats_exact_prior_and_trained_diagonal() {
    let learned = train(PfnMode::Learned, 42);
    let diagonal = train(PfnMode::Diagonal, 42);
    let analytic = model(PfnMode::Analytic, 2, 42).freeze().unwrap();
    let mut loss = [0.; 4];
    for seed in 50000..50512 {
        let task = coins(seed);
        for (sum, net) in loss.iter_mut().zip([&learned, &diagonal, &analytic]) {
            *sum -= predict(net, &task).log_prob(&task.outcomes).unwrap() / 512.;
        }
        loss[3] -= prior_joint(&task.outcomes) / 512.;
    }
    eprintln!("Mean held-out block NLL [joint, diagonal, analytic, exact prior] = {loss:?}");
    assert!(
        loss[1..].iter().all(|other| loss[0] + 0.05 < *other),
        "{loss:?}"
    );
    assert_eq!(
        serde_json::to_string(&learned).unwrap(),
        serde_json::to_string(&train(PfnMode::Learned, 42)).unwrap()
    );
}

#[test]
fn frozen_roundtrip_and_projectivity_after_mixed_training() {
    let mut learner = model(PfnMode::Learned, 8, 7);
    let mut state = learner.training_state();
    let tasks = [synthetic::nig(1), synthetic::bimodal_bma(2), coins(5)];
    learner.train_batch(&tasks, &mut state).unwrap();
    let frozen = learner.freeze().unwrap();
    let bytes = serde_json::to_vec(&frozen).unwrap();
    let restored: FrozenPfn = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(bytes, serde_json::to_vec(&restored).unwrap());
    let mut task = tasks[0].clone();
    task.context.group_ids = (0..32).map(|j| j % 3).collect();
    let a = predict(&frozen, &task);
    task.context.outcomes.reverse();
    task.context.features.reverse();
    task.context.timestamps.reverse();
    task.context.group_ids.reverse();
    for id in &mut task.context.group_ids {
        *id += 10;
    }
    for q in &mut task.queries {
        q.group_id += 10;
    }
    task.outcomes.fill(1e80);
    assert_eq!(a.table(), predict(&restored, &task).table());
    task.queries.reverse();
    let b = predict(&restored, &task);
    assert_eq!(a.table().gate_counts, b.table().gate_counts);
    let mut rng = Substream::new(0, PhaseDomain::Production, 0, 0);
    let mut sample = a.draw(&mut rng.clone()).unwrap();
    sample.reverse();
    assert_eq!(sample, b.draw(&mut rng).unwrap());
    for (j, query) in task.queries.iter().enumerate() {
        let solo = restored
            .condition(&task.context, &task.spec)
            .unwrap()
            .predict(std::slice::from_ref(query))
            .unwrap();
        let counts = b.marginal(j).unwrap().counts().to_vec();
        assert_eq!(a.marginal(3 - j).unwrap().counts(), counts);
        assert_eq!(solo.marginal(0).unwrap().counts(), counts);
        assert_eq!(solo.table().gate_counts, b.table().gate_counts);
    }
    task.queries[0].features[1] = 1e3;
    assert_eq!(
        predict(&restored, &task).marginal(1).unwrap().counts(),
        b.marginal(1).unwrap().counts()
    );
    task.queries[1].event_id = task.queries[0].event_id;
    assert!(
        restored
            .condition(&task.context, &task.spec)
            .unwrap()
            .predict(&task.queries)
            .is_err()
    );
    let mut value = serde_json::to_value(&frozen).unwrap();
    value["head"]["l0"]["w"] = serde_json::json!([]);
    assert!(serde_json::from_value::<FrozenPfn>(value).is_err());
}

#[test]
fn generated_designs_have_shared_history_and_valid_laws() {
    let base = synthetic::adstock_hill(3, false);
    let changed = synthetic::adstock_hill(3, true);
    assert_eq!(base.context, changed.context);
    assert_ne!(
        base.spec.bank_candidates[0].query_features[6],
        changed.spec.bank_candidates[0].query_features[6]
    );
    assert_eq!(base, synthetic::adstock_hill(3, false));
    let net = model(PfnMode::Analytic, 8, 0).freeze().unwrap();
    for task in [
        base,
        changed,
        synthetic::its(7),
        synthetic::bimodal_bma(12),
        synthetic::nig(9),
    ] {
        let law = predict(&net, &task);
        assert!(law.log_prob(&task.outcomes).unwrap().is_finite());
        assert_eq!(law.table().gate_counts.iter().sum::<u64>(), DYADIC_M);
        assert!(
            law.table()
                .state_cell_counts
                .chunks_exact(law.table().n_cells)
                .all(|row| row.iter().sum::<u64>() == DYADIC_M && !row.contains(&0))
        );
        assert!(
            law.linear_moments(&vec![1.; task.queries.len()])
                .unwrap()
                .variance
                .unwrap()
                > 0.
        );
    }
}

#[test]
fn balanced_preserves_the_untrained_diagonal_marginals() {
    let task = synthetic::bimodal_bma(17);
    let diagonal = predict(&model(PfnMode::Diagonal, 8, 1).freeze().unwrap(), &task);
    let balanced = predict(&model(PfnMode::Balanced, 8, 1).freeze().unwrap(), &task);
    let mut marginal_sum = 0.;
    for (j, &y) in task.outcomes.iter().enumerate() {
        let marginal = diagonal.marginal(j).unwrap();
        marginal_sum += marginal.log_prob(y).unwrap();
        assert_eq!(marginal.counts(), balanced.marginal(j).unwrap().counts());
    }
    assert!((diagonal.log_prob(&task.outcomes).unwrap() - marginal_sum).abs() < 1e-12);
    assert!((balanced.log_prob(&task.outcomes).unwrap() - marginal_sum).abs() > 1e-4);
}

#[test]
fn candidate_evidence_controls_gate_and_survives_query_subsetting() {
    let net = model(PfnMode::Analytic, 8, 39).freeze().unwrap();
    let mut task = synthetic::bimodal_bma(83);
    task.spec.bank_candidates[0].prior_weight = 0.3;
    task.spec.bank_candidates[1].prior_weight = 0.7;
    let cache = net.condition(&task.context, &task.spec).unwrap();
    let banks = cache.banks();
    let p0 = 1. / (1. + (0.7 / 0.3) * (banks[1].log_evidence - banks[0].log_evidence).exp());
    let joint = cache.predict(&task.queries).unwrap();
    let first_mass = joint.table().gate_counts[..4].iter().sum::<u64>();
    let tickets = f64::from(u32::try_from(first_mass).unwrap());
    assert!((tickets - p0 * 16_777_216.).abs() < 6.);
    for candidate in &mut task.spec.bank_candidates {
        candidate.query_features = vec![candidate.query_features[2].clone()];
        candidate.context_features.reverse();
    }
    task.queries = vec![task.queries[2].clone()];
    task.context.features.reverse();
    task.context.outcomes.reverse();
    task.context.timestamps.reverse();
    let solo = predict(&net, &task);
    assert_eq!(joint.table().gate_counts, solo.table().gate_counts);
    assert_eq!(
        joint.marginal(2).unwrap().counts(),
        solo.marginal(0).unwrap().counts()
    );
}
