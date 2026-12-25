//! Bad-condition & parity tests for 10WH Win #17 (`numenomics-sbi`).
//! Fast in debug mode (`< 5s`) via `const RELEASE: bool = !cfg!(debug_assertions);`.

#![allow(clippy::cast_precision_loss)]

use numenomics_core::oracle::EvalOutcome;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_sbi::adapter::{
    DefensiveMixtureAdapter, ExternalProposalAdapter, ProposalContext, ProposalScope,
    StudentTDefensiveProposal,
};
use numenomics_sbi::cap::{CapBlockProposal, CapConfig, CapHeadKind, block_csir_step};
use numenomics_sbi::pfn::{
    Context, DeFinettiEpistemicPFN, PfnConfig, PfnMode, Query, ResponseKind, VisibleSpec,
};
use numenomics_sbi::prism::chart_mixture_rqs::{
    ChartMixtureRqs, ChartMixtureRqsConfig, PrismHaarRqs, PrismHaarRqsConfig,
};
use numenomics_sbi::prism::{ParamSupport, Prism, PrismConfig};
use numenomics_sbi::tailflow::{MultiFidelityConfig, TailFlowConfig, TailFlowSbi};

const RELEASE: bool = !cfg!(debug_assertions);

/// Wrapper that intentionally bypasses `CapBlockProposal`'s cached `log_prob_batch` /
/// `sample_and_log_prob_with_incumbent` overrides so we can verify bit-exact `0.0` parity
/// against the uncached reference path.
struct UncachedProposalRef<'a, P>(&'a P);

impl<P: ExternalProposalAdapter> ExternalProposalAdapter for UncachedProposalRef<'_, P> {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn scope(&self) -> ProposalScope {
        self.0.scope()
    }
    fn sample(
        &self,
        n: usize,
        context: ProposalContext<'_>,
        rng: &mut Substream,
    ) -> Result<Vec<Vec<f64>>, numenomics_sbi::SbiError> {
        self.0.sample(n, context, rng)
    }
    fn log_prob(&self, theta: &[f64], context: ProposalContext<'_>) -> Option<f64> {
        self.0.log_prob(theta, context)
    }
    fn trained_prior_log_prob(&self, theta: &[f64]) -> Option<f64> {
        self.0.trained_prior_log_prob(theta)
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn cap_block_csir_cached_fast_path_is_bit_exact_across_heads_k_and_bad_contexts() {
    let heads = [
        CapHeadKind::StudentTMixture {
            n_components: 3,
            df: 6.0,
        },
        CapHeadKind::RqsCoupling {
            n_layers: 2,
            n_bins: 6,
            bound: 4.0,
            base_df: Some(6.0),
        },
    ];
    let ks: &[usize] = if RELEASE { &[2, 16, 64] } else { &[2, 8, 16] };

    for head_kind in heads {
        let cfg = CapConfig {
            item_dim: 2,
            hyper_dim: 2,
            param_dim: 3,
            elem_hidden: 12,
            summary_dim: 8,
            head_hidden: 12,
            head_kind,
            ..CapConfig::default()
        };
        let prop = CapBlockProposal::new(cfg, 0).unwrap();
        let uncached = UncachedProposalRef(&prop);
        let hyper = [0.25, -0.5];
        let incumbent = [0.1, -0.2, 0.3];

        // Bad condition: empty context must cleanly fail on both cached & uncached paths
        let empty_ctx = ProposalContext::block(0, &[], &hyper);
        assert!(
            prop.log_prob_batch(&[incumbent.to_vec()], empty_ctx)
                .is_none()
        );
        assert!(
            block_csir_step(
                &incumbent,
                None,
                2,
                &prop,
                empty_ctx,
                |_| Ok(EvalOutcome::Finite(0.0)),
                &mut Substream::new(1, PhaseDomain::Production, 0, 0),
            )
            .is_err()
        );

        // Bad condition: K = 1 must error in block_csir_step, while log_prob_batch supports K=0,1
        let one_item = [0.5, -0.3];
        let one_ctx = ProposalContext::block(0, &one_item, &hyper);
        assert!(
            block_csir_step(
                &incumbent,
                None,
                1,
                &prop,
                one_ctx,
                |_| Ok(EvalOutcome::Finite(0.0)),
                &mut Substream::new(1, PhaseDomain::Production, 0, 0),
            )
            .is_err()
        );
        assert_eq!(prop.log_prob_batch(&[], one_ctx), Some(vec![]));
        let lp1_batch = prop.log_prob_batch(&[incumbent.to_vec()], one_ctx).unwrap();
        let lp1_ref = prop.log_prob(&incumbent, one_ctx).unwrap();
        assert_eq!(lp1_batch[0].to_bits(), lp1_ref.to_bits());

        // Test 1-item context (M=1) and multi-item context (M=12) across all K values
        for &m_items in &[1_usize, 12] {
            let mut data_rng = Substream::new(9 + m_items as u64, PhaseDomain::Pilot, 0, 0);
            let items_flat: Vec<f64> = (0..m_items * 2).map(|_| data_rng.normal_f64()).collect();
            let ctx = ProposalContext::block(0, &items_flat, &hyper);

            for &k in ks {
                let mut rng_fast = Substream::new(1000 + k as u64, PhaseDomain::Production, 0, 0);
                let mut rng_ref = rng_fast.clone();
                let res_fast = block_csir_step(
                    &incumbent,
                    None,
                    k,
                    &prop,
                    ctx,
                    |th| {
                        Ok(EvalOutcome::Finite(
                            -0.5 * th.iter().map(|x| x * x).sum::<f64>(),
                        ))
                    },
                    &mut rng_fast,
                )
                .unwrap();
                let res_ref = block_csir_step(
                    &incumbent,
                    None,
                    k,
                    &uncached,
                    ctx,
                    |th| {
                        Ok(EvalOutcome::Finite(
                            -0.5 * th.iter().map(|x| x * x).sum::<f64>(),
                        ))
                    },
                    &mut rng_ref,
                )
                .unwrap();

                assert_eq!(res_fast.accepted_fresh, res_ref.accepted_fresh);
                assert_eq!(
                    res_fast.log_evidence_est.to_bits(),
                    res_ref.log_evidence_est.to_bits(),
                    "log_evidence_est bit-exact mismatch for {head_kind:?}, M={m_items}, K={k}"
                );
                assert_eq!(res_fast.chi2_hat.to_bits(), res_ref.chi2_hat.to_bits());
                assert_eq!(res_fast.ess.to_bits(), res_ref.ess.to_bits());
                for (a, b) in res_fast.next_state.iter().zip(&res_ref.next_state) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                for (a, b) in res_fast.rb_mean.iter().zip(&res_ref.rb_mean) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }

        // Also check DefensiveMixtureAdapter::log_prob_batch bit-exactness
        let def = StudentTDefensiveProposal::isotropic(3, 2.0, 5.0, ProposalScope::Global).unwrap();
        let mix = DefensiveMixtureAdapter::new(prop, def, 0.2).unwrap();
        let cands = vec![vec![0.1, 0.2, 0.3], vec![-1.0, 0.5, 2.0]];
        let lps = mix.log_prob_batch(&cands, one_ctx).unwrap();
        for (c, lp) in cands.iter().zip(lps) {
            assert_eq!(lp.to_bits(), mix.log_prob(c, one_ctx).unwrap().to_bits());
        }
    }
}

#[test]
fn pfn_autodiscover_predict_is_deterministic_and_valid() {
    let mut rng = Substream::new(321, PhaseDomain::Pilot, 0, 0);
    let n = if RELEASE { 60 } else { 24 };
    let d = 4;
    let m = 6;
    let features: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
        .collect();
    let outcomes: Vec<f64> = features
        .iter()
        .map(|x| 0.7 * x[0] - 0.4 * x[1] + 0.3 * rng.normal_f64())
        .collect();
    let context = Context {
        features,
        outcomes,
        ..Context::default()
    };
    let queries: Vec<Query> = (0..m)
        .map(|_| Query::new((0..d).map(|_| rng.normal_f64()).collect()))
        .collect();
    let spec = VisibleSpec {
        feature_dim: d,
        response_kind: ResponseKind::Continuous,
        auto_discover: Some(true),
        ..VisibleSpec::default()
    };
    let net = DeFinettiEpistemicPFN::new(
        PfnConfig {
            mode: PfnMode::Analytic,
            n_interior_bars: 16,
            ..PfnConfig::default()
        },
        &mut Substream::new(7, PhaseDomain::Pilot, 0, 0),
    )
    .unwrap()
    .freeze()
    .unwrap();

    let p1 = net
        .condition(&context, &spec)
        .unwrap()
        .predict(&queries)
        .unwrap();
    let p2 = net
        .condition(&context, &spec)
        .unwrap()
        .predict(&queries)
        .unwrap();
    assert_eq!(p1.table(), p2.table());
    assert_eq!(p1.continuous_law(), p2.continuous_law());
    let y_test = vec![0.0; m];
    assert!(p1.log_prob(&y_test).unwrap().is_finite());
}

#[test]
fn tailflow_fit_and_multifidelity_bad_conditions_and_convergence() {
    let mut rng = Substream::new(555, PhaseDomain::Pilot, 0, 0);
    let dy = 3;
    let d = 2;
    let n = if RELEASE { 64 } else { 20 };
    let thetas: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..d).map(|_| rng.normal_f64()).collect())
        .collect();
    let ys: Vec<Vec<f64>> = thetas
        .iter()
        .map(|th| {
            (0..dy)
                .map(|j| th[j % d] + 0.25 * rng.normal_f64())
                .collect()
        })
        .collect();

    // Test bs=1, bs=7, and rw=0.0 vs rw=0.5 cleanly without panics or NaNs
    for &(bs, rw) in &[(1_usize, 0.5), (7, 0.0), (7, 0.5)] {
        let cfg = TailFlowConfig {
            data_dim: dy,
            param_dim: d,
            summary_dim: 8,
            hidden_dim: 16,
            epochs: 2,
            batch_size: bs,
            ratio_loss_weight: rw,
            ..TailFlowConfig::default()
        };
        let mut model = TailFlowSbi::new(cfg).unwrap();
        let sum = model.fit(&ys, &thetas, None).unwrap();
        assert!(sum.initial_flow_loss.is_finite());
        assert!(sum.final_flow_loss.is_finite());
        assert!(sum.final_ratio_loss.is_finite());
    }

    // Test fit_multifidelity with small odd batch sizes
    let n_c = 6;
    let ys_cl: Vec<Vec<f64>> = ys[..n_c]
        .iter()
        .map(|row| row.iter().map(|&v| v + 0.1 * rng.normal_f64()).collect())
        .collect();
    let cfg = TailFlowConfig {
        data_dim: dy,
        param_dim: d,
        summary_dim: 8,
        hidden_dim: 16,
        ratio_loss_weight: 0.5,
        ..TailFlowConfig::default()
    };
    let mut mf_model = TailFlowSbi::new(cfg).unwrap();
    let mf_sum = mf_model
        .fit_multifidelity(
            &ys,
            &thetas,
            &ys[..n_c],
            &ys_cl,
            &thetas[..n_c],
            &MultiFidelityConfig {
                epochs: 3,
                low_batch_size: 7,
                coupled_batch_size: 3,
                ..MultiFidelityConfig::default()
            },
        )
        .unwrap();
    assert!(mf_sum.initial_flow_loss.is_finite());
    assert!(mf_sum.final_flow_loss.is_finite());
    assert!(mf_sum.final_ratio_loss.is_finite());
}

#[test]
#[allow(clippy::too_many_lines)]
fn prism_batched_density_and_sampling_match_single_point_including_out_of_support() {
    let mut rng = Substream::new(808, PhaseDomain::Pilot, 0, 0);
    let n_tot = 40;
    let dy = 3;
    let dth = 2;
    let y_flat: Vec<f64> = (0..n_tot * dy).map(|_| rng.normal_f64()).collect();
    let th_flat: Vec<f64> = (0..n_tot * dth)
        .map(|i| {
            if i % dth == 0 {
                rng.normal_f64().exp() // positive support
            } else {
                rng.normal_f64()
            }
        })
        .collect();

    let cfg = PrismConfig {
        max_epochs: Some(2),
        hidden_dim: Some(16),
        enable_mdn: true,
        enable_haar_rqs: true,
        enable_cm_rqs: true,
        enable_linear_gaussian: true,
        enable_local_kde: false,
        flow_blocks: 2,
        cm_charts: 2,
        cm_residual_blocks: 2,
        ..PrismConfig::default()
    };
    let art = Prism::fit_dense(
        &y_flat,
        n_tot,
        dy,
        &th_flat,
        dth,
        Some(vec![
            ParamSupport::LowerBounded { lo: 0.0 },
            ParamSupport::Unbounded,
        ]),
        &cfg,
    )
    .unwrap();
    let cond = art.condition_dense(&y_flat[0..dy]).unwrap();

    // Empty batch
    assert_eq!(cond.log_prob_batch(&[], 0).unwrap(), Vec::<f64>::new());
    let (d0, l0) = cond.sample(0, &mut rng).unwrap();
    assert_eq!(d0.len(), 0);
    assert_eq!(l0.len(), 0);

    // Sample batch and verify exact density parity against single-point `cond.log_prob`
    let (draws, lqs) = cond.sample(16, &mut rng).unwrap();
    let mut eval_th: Vec<f64> = draws.iter().flatten().copied().collect();
    // Append an out-of-support point (negative value for Positive coordinate) + extreme tail point
    eval_th.extend_from_slice(&[-1.0, 0.5]);
    eval_th.extend_from_slice(&[1e-4, 50.0]);
    let n_pts = eval_th.len() / dth;

    let batch_lps = cond.log_prob_batch(&eval_th, n_pts).unwrap();
    for i in 0..n_pts {
        let single = cond.log_prob(&eval_th[i * dth..(i + 1) * dth]).unwrap();
        if single.is_infinite() {
            assert_eq!(batch_lps[i], single);
        } else {
            assert!(
                (batch_lps[i] - single).abs() < 1e-11,
                "Prism batch vs single mismatch at i={i}: {} vs {single}",
                batch_lps[i]
            );
        }
    }
    for i in 0..draws.len() {
        assert!(
            (lqs[i] - batch_lps[i]).abs() < 1e-11,
            "ConditionedPrism::sample log_q mismatch at i={i}"
        );
    }

    // Direct HaarRqs & ChartMixtureRqs batch vs scalar parity
    let s_dim = 6;
    let s_obs: Vec<f64> = (0..s_dim).map(|_| rng.normal_f64()).collect();
    let haar = PrismHaarRqs::fit(
        &(0..20 * s_dim)
            .map(|_| rng.normal_f64())
            .collect::<Vec<_>>(),
        &(0..20 * dth).map(|_| rng.normal_f64()).collect::<Vec<_>>(),
        20,
        s_dim,
        dth,
        &PrismHaarRqsConfig {
            n_blocks: 2,
            n_bins: 6,
            hidden_dim: 16,
            max_epochs: 1,
            ..PrismHaarRqsConfig::default()
        },
    )
    .unwrap();
    let cm = ChartMixtureRqs::new(
        s_dim,
        dth,
        &ChartMixtureRqsConfig {
            n_charts: 3,
            n_residual_blocks: 2,
            n_bins: 6,
            chart_hidden_dim: 16,
            flow_hidden_dim: 16,
            ..ChartMixtureRqsConfig::default()
        },
        &mut rng,
    )
    .unwrap();
    let us_flat = vec![0.2, -0.3, 50.0, -50.0, -1.5, 2.2];
    let mut haar_out = vec![0.0; 3];
    haar.log_prob_u_batch(&us_flat, &s_obs, 3, &mut haar_out);
    let mut cm_out = vec![0.0; 3];
    cm.log_prob_u_batch(&us_flat, &s_obs, 3, &mut cm_out);
    for i in 0..3 {
        let u = &us_flat[i * dth..(i + 1) * dth];
        assert!((haar_out[i] - haar.log_prob_u(u, &s_obs)).abs() < 1e-12);
        assert!((cm_out[i] - cm.log_prob_u(u, &s_obs)).abs() < 1e-12);
    }
}
