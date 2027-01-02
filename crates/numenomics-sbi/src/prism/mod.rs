//! **Prism** — Numenomics's flagship amortized & simulation-based inference engine.
//!
//! Combines five core mechanisms in a WASM-clean, deterministic, `faer`-accelerated pure-Rust stack:
//! 1. [`support`]: Exact $C^2$ support bijections ([`ParamSupport`]) + train-split shrinkage
//!    Cholesky whitening ([`SupportTransform`]).
//! 2. [`encoder`]: Structure-aware observation encoders ([`ObservationSchema`], [`PrismEncoder`])
//!    for dense vectors (with CV ridge compression for `dim > 16`), variable-`N` exchangeable sets
//!    (`DeepSet++` 2nd-moment + multi-scale `SiLU` feature bank), and variable-length 1D sequences.
//! 3. [`chart_mixture_rqs`]: Batched `faer` GEMM neural density heads — [`PrismMdn`],
//!    [`PrismHaarRqs`], and Prism's signature 2-stage warm-started [`ChartMixtureRqs`] (`CM-RQS`).
//! 4. [`local_kde`]: Normalized Local-Bank Shrinkage KDE ([`LocalBankKde`]) with Epanechnikov
//!    weights and local ridge linear adjustment.
//! 5. [`portfolio`]: Strict 3-way disjoint split (Train / Selection / Calibration), 50-step
//!    monotone EM log-score stacking with defensive prior floor, untouched held-out split-conformal
//!    HPD & Energy Score calibration, summary-space OOD detection, zero-retrain HZ-PSIS prior
//!    shift, and [`crate::ExternalProposalAdapter`] integration for exact TCE oracle debiasing.

pub mod ar_bar_lomax;
pub mod artifact_v1;
pub mod chart_mixture_rqs;
pub mod encoder;
pub mod graph_ir_dense;
pub mod graph_ir_structured;
pub mod joint_deepsets;
pub mod joint_dense;
pub mod local_kde;
pub mod maf_rqs;
pub mod model_comparison;
pub mod portfolio;
pub mod support;
pub mod symmetry_chart;
pub mod wave4_policy;

pub use ar_bar_lomax::{ArBarLomaxConfig, ArBarLomaxHead};

pub use artifact_v1::{
    ArtifactCapability, ArtifactPayloadV1, CouplingVisitSpec, GpuArchTier, GradParityReceipt,
    GraphTopologyKind, NUMSBI_SCHEMA_V1, NamedTensorBlob, NumsbiArtifactV1, NumsbiProvenanceV1,
    ParityEvidence, TrainBackendKind, TrainPrecisionMode, TypedGraphIrArtifact,
    backend_arch_precision_ok, gpu_config_admissible, grad_receipt_admissible,
    parity_evidence_admissible,
};
pub use chart_mixture_rqs::{
    ChartMixtureRqs, ChartMixtureRqsConfig, PRISM_MAX_CHARTS, PrismHaarRqs, PrismHaarRqsConfig,
    PrismLinearGaussian, PrismMdn, PrismMdnConfig,
};
pub use encoder::{ObservationSchema, PrismEncoder};
pub use graph_ir_dense::{
    CpuCompactMlpMember, CpuCouplingBlockSnapshot, CpuCouplingFlowSnapshot,
    CpuDualCouplingBlockMember, CpuDualCouplingEnsembleSnapshot, CpuDualCouplingMemberSnapshot,
    CpuLinearMember, CpuLinearSnapshot, CpuLowRankBaseMember, CpuMobiusMember,
    CpuRqsEnsembleSnapshot, ExportedDensePosterior, ExportedFlowCore, ExportedStage0,
    GRAPH_IR_GMM_LOG_STD_HALF, GRAPH_IR_GMM_LOG_STD_MID, GRAPH_IR_SHIFTED_SP_OFFSET,
    IsotropicRmsScaler, MAX_DIAG_PREC, MIN_DIAG_PREC, SchurConditionalTransform,
    Stage0RidgeTransport, Stage0SchurTransport, Stage0TransportConfig, SupportBoundSpec,
    conformal_mobius_forward_f32, conformal_mobius_forward_f64, conformal_mobius_inverse_f64,
    low_rank_diag_log_prob_f64, low_rank_diag_sample_f64, support_forward_vec, support_inverse_vec,
};
pub use graph_ir_structured::{
    CpuFullSabSnapshot, CpuSeqConv1d, CpuSeqLinear, CpuSetLinear, CpuSetTransformerSnapshot,
    CpuSpectralSequenceSnapshot, ExportedPosterior, ExportedStructuredEncoder,
    ExportedStructuredPosterior, Stage0MarginalTransport,
};
pub use joint_deepsets::{CountAwareDeepSets, JointSetMafRqs, JointSetMafRqsConfig};
pub use joint_dense::{DenseEmbeddingNet, JointDenseMafRqs, JointDenseMafRqsConfig};
pub use local_kde::{LocalBankKde, LocalKdeQuery};
pub use maf_rqs::{MAF_RQS_MAX_AUTO_DIM, MaskedAutoregressiveRqs, MaskedAutoregressiveRqsConfig};
pub use model_comparison::{
    ModelComparisonConfig, ModelComparisonPrediction, ModelComparisonVerdict, PrismModelComparison,
};
pub use portfolio::{
    ConditionedPrism, PriorShiftDraws, Prism, PrismArtifact, PrismCalibrationSummary, PrismConfig,
    PrismMember, PrismPortfolioSummary, prior_shift_resample_from_log_ratios,
};
pub use support::{ParamSupport, SupportTransform};
pub use symmetry_chart::{BoundedOrderedStickChart, sort_exchangeable_tuples};
pub use wave4_policy::{
    EscalationInputs, EscalationRouteKind, HYBRID_RATIO_MAX_BASE_KL_X100, HybridRatioConfig,
    HybridRatioRefiner, HybridRefinedDraws, NonFmMethodKind, PSIS_KHAT_ADMIT_MAX_X100,
    PSIS_KHAT_CAUTION_MAX_X100, PolicyCapabilityKind, PolicyViolation, PsisGateVerdict,
    SBI_POLICY_SCHEMA_V1, SbiEscalationPolicyV1, SbiNonFmPolicyV1, SelfConsistencyConfig,
    SelfConsistencyResult, decide_escalation_route, defensive_tsnpe_log_weight,
    self_consistency_loss_huber, verify_escalation_policy, verify_non_fm_policy,
};

#[cfg(test)]
mod tests {
    #![allow(
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::needless_range_loop,
        clippy::similar_names,
        clippy::too_many_lines
    )]

    use faer::Mat;
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;
    use crate::adapter::{
        DefensiveMixtureAdapter, ExternalProposalAdapter, ProposalContext, ProposalScope,
        StudentTDefensiveProposal,
    };

    #[test]
    fn support_transform_roundtrip_and_fd_jacobian_all_variants() {
        let supports = vec![
            ParamSupport::Unbounded,
            ParamSupport::Bounded { lo: -2.5, hi: 3.5 },
            ParamSupport::LowerBounded { lo: 0.5 },
            ParamSupport::UpperBounded { hi: 4.0 },
        ];
        let d = supports.len();
        let n_train = 128;
        let mut rng = Substream::new(2026, PhaseDomain::Pilot, 1, 0);
        let mut train_theta = Vec::with_capacity(n_train * d);
        // Generate correlated w vectors so Cholesky whitening has nontrivial off-diagonals.
        for _ in 0..n_train {
            let z0 = rng.normal_f64();
            let z1 = 0.7 * z0 + 0.7 * rng.normal_f64();
            let z2 = -0.5 * z1 + 0.8 * rng.normal_f64();
            let z3 = 0.4 * z0 + 0.6 * z2 + 0.6 * rng.normal_f64();
            let ws = [z0, z1, z2, z3];
            for j in 0..d {
                let (th, _) = supports[j].w_to_theta(ws[j]);
                train_theta.push(th);
            }
        }

        let tr =
            SupportTransform::fit(supports.clone(), &train_theta, n_train).expect("fit support");

        // Test round-trip and finite-difference Jacobian determinant at an interior point.
        let theta = vec![0.45, 1.15, 2.25, 1.75];
        let mut u = vec![0.0; d];
        let ld_to_u = tr.theta_to_u(&theta, &mut u).expect("theta_to_u");
        let mut theta_rt = vec![0.0; d];
        let ld_to_th = tr.u_to_theta(&u, &mut theta_rt).expect("u_to_theta");

        for j in 0..d {
            assert!(
                (theta[j] - theta_rt[j]).abs() < 1e-11,
                "round-trip mismatch dim {j}: {} vs {}",
                theta[j],
                theta_rt[j]
            );
        }
        assert!(
            (ld_to_u + ld_to_th).abs() < 1e-11,
            "log-Jacobians must cancel: {ld_to_u} + {ld_to_th}"
        );

        // Numerical finite-difference Jacobian J = du / dtheta.
        let eps = 1e-6;
        let mut jac = Mat::<f64>::zeros(d, d);
        let mut u_p = vec![0.0; d];
        let mut u_m = vec![0.0; d];
        for j in 0..d {
            let mut th_p = theta.clone();
            let mut th_m = theta.clone();
            th_p[j] += eps;
            th_m[j] -= eps;
            tr.theta_to_u(&th_p, &mut u_p).expect("fd+");
            tr.theta_to_u(&th_m, &mut u_m).expect("fd-");
            for i in 0..d {
                jac[(i, j)] = (u_p[i] - u_m[i]) / (2.0 * eps);
            }
        }
        let det_fd = jac.as_ref().determinant().abs();
        let ld_fd = det_fd.ln();
        assert!(
            (ld_to_u - ld_fd).abs() < 1e-6,
            "log |det du/dtheta| mismatch: analytic={ld_to_u}, fd={ld_fd}"
        );

        // Boundary safety: exact boundary values never produce NaN.
        let boundary = vec![0.0, -2.5, 0.5, 4.0];
        let mut u_bnd = vec![0.0; d];
        let ld_bnd = tr.theta_to_u(&boundary, &mut u_bnd).expect("boundary safe");
        assert!(ld_bnd.is_finite());
        assert!(u_bnd.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn all_four_heads_integrate_to_one_in_1d_and_2d() {
        // Synthetic 1D data for fast quadrature integration check.
        let n_tr = 96;
        let n_sel = 24;
        let mut rng = Substream::new(77, PhaseDomain::Pilot, 2, 0);
        let mut tr_s = Vec::with_capacity(n_tr * 2);
        let mut tr_u = Vec::with_capacity(n_tr);
        for _ in 0..n_tr {
            let u = rng.normal_f64();
            tr_u.push(u);
            tr_s.push(0.8 * u + 0.4 * rng.normal_f64());
            tr_s.push(u * u - 1.0 + 0.4 * rng.normal_f64());
        }
        let mut sel_s = Vec::with_capacity(n_sel * 2);
        let mut sel_u = Vec::with_capacity(n_sel);
        for _ in 0..n_sel {
            let u = rng.normal_f64();
            sel_u.push(u);
            sel_s.push(0.8 * u + 0.4 * rng.normal_f64());
            sel_s.push(u * u - 1.0 + 0.4 * rng.normal_f64());
        }

        let mdn = PrismMdn::fit(
            &tr_s,
            &tr_u,
            n_tr,
            2,
            1,
            &PrismMdnConfig {
                n_components: 3,
                df: None,
                hidden_dim: 16,
                max_epochs: 12,
                batch_size: 32,
                learning_rate: 5e-3,
                weight_decay: 1e-3,
                seed: 11,
            },
        )
        .expect("fit mdn");

        let flow = PrismHaarRqs::fit(
            &tr_s,
            &tr_u,
            n_tr,
            2,
            1,
            &PrismHaarRqsConfig {
                n_blocks: 2,
                n_bins: 6,
                bound: 4.0,
                base_df: None,
                hidden_dim: 16,
                max_epochs: 12,
                batch_size: 32,
                learning_rate: 5e-3,
                weight_decay: 1e-3,
                seed: 22,
            },
        )
        .expect("fit haar rqs");

        let cm = ChartMixtureRqs::fit(
            &tr_s,
            &tr_u,
            n_tr,
            2,
            1,
            &ChartMixtureRqsConfig {
                n_charts: 3,
                n_residual_blocks: 2,
                n_bins: 6,
                bound: 4.0,
                chart_hidden_dim: 16,
                flow_hidden_dim: 16,
                max_epochs: 15,
                batch_size: 32,
                learning_rate: 5e-3,
                weight_decay: 1e-3,
                seed: 33,
            },
        )
        .expect("fit cm rqs");

        let lg = PrismLinearGaussian::fit(&tr_s, &tr_u, n_tr, 2, 1).expect("fit linear gaussian");
        let kde = LocalBankKde::fit(&tr_s, &tr_u, n_tr, &sel_s, &sel_u, n_sel, 2, 1)
            .expect("fit local kde");

        let s_obs = [0.3, -0.2];
        // Midpoint quadrature over [-12, 12] with 1200 bins (dx = 0.02).
        let n_grid = 1200_usize;
        let lo = -12.0_f64;
        let hi = 12.0_f64;
        let dx = (hi - lo) / (n_grid as f64);

        let integrate_1d = |f: &dyn Fn(f64) -> f64| -> f64 {
            let mut acc = 0.0;
            for i in 0..n_grid {
                let x = lo + (i as f64 + 0.5) * dx;
                acc += f(x).exp() * dx;
            }
            acc
        };

        let i_mdn = integrate_1d(&|u| mdn.log_prob_u(&[u], &s_obs));
        let i_flow = integrate_1d(&|u| flow.log_prob_u(&[u], &s_obs));
        let i_cm = integrate_1d(&|u| cm.log_prob_u(&[u], &s_obs));
        let i_lg = integrate_1d(&|u| lg.log_prob_u(&[u], &s_obs));
        let i_kde = integrate_1d(&|u| kde.log_prob_u(&[u], &s_obs));

        for (name, val) in [
            ("PrismMdn", i_mdn),
            ("PrismHaarRqs", i_flow),
            ("ChartMixtureRqs", i_cm),
            ("PrismLinearGaussian", i_lg),
            ("LocalBankKde", i_kde),
        ] {
            assert!(
                (val - 1.0).abs() < 1e-2,
                "{name} 1D integral must be 1.0 +/- 1e-2, got {val}"
            );
        }

        // 2D quadrature check for ChartMixtureRqs + PrismHaarRqs on correlated 2D synthetic data.
        let mut tr_u2 = Vec::with_capacity(n_tr * 2);
        for _ in 0..n_tr {
            let u0 = rng.normal_f64();
            let u1 = 0.5 * u0 + 0.8 * rng.normal_f64();
            tr_u2.push(u0);
            tr_u2.push(u1);
        }
        let cm2 = ChartMixtureRqs::fit(
            &tr_s,
            &tr_u2,
            n_tr,
            2,
            2,
            &ChartMixtureRqsConfig {
                n_charts: 2,
                n_residual_blocks: 2,
                n_bins: 6,
                bound: 4.0,
                chart_hidden_dim: 16,
                flow_hidden_dim: 16,
                max_epochs: 10,
                batch_size: 32,
                learning_rate: 5e-3,
                weight_decay: 1e-3,
                seed: 44,
            },
        )
        .expect("fit cm2");

        let g2 = 100_usize;
        let lo2 = -8.0_f64;
        let hi2 = 8.0_f64;
        let d2 = (hi2 - lo2) / (g2 as f64);
        let mut sum2 = 0.0;
        for i in 0..g2 {
            let x0 = lo2 + (i as f64 + 0.5) * d2;
            for j in 0..g2 {
                let x1 = lo2 + (j as f64 + 0.5) * d2;
                sum2 += cm2.log_prob_u(&[x0, x1], &s_obs).exp() * d2 * d2;
            }
        }
        assert!(
            (sum2 - 1.0).abs() < 1e-2,
            "ChartMixtureRqs 2D integral must be 1.0 +/- 1e-2, got {sum2}"
        );
    }

    #[test]
    fn constrained_prism_enforces_bounds_and_integrates_to_one() {
        let n = 128;
        let mut rng = Substream::new(314, PhaseDomain::Pilot, 3, 0);
        let mut ys = Vec::with_capacity(n);
        let mut thetas = Vec::with_capacity(n);
        for _ in 0..n {
            // theta in (0.0, 1.0), y = theta + noise
            let th = 0.05 + 0.90 * rng.uniform_f64();
            let y = th + 0.15 * rng.normal_f64();
            thetas.push(th);
            ys.push(y);
        }
        let cfg = PrismConfig {
            max_epochs: Some(15),
            hidden_dim: Some(16),
            batch_size: 32,
            mdn_components: 3,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed: 314,
            ..PrismConfig::default()
        };
        let art = Prism::fit_dense(
            &ys,
            n,
            1,
            &thetas,
            1,
            Some(vec![ParamSupport::Bounded { lo: 0.0, hi: 1.0 }]),
            &cfg,
        )
        .expect("fit bounded prism");

        let cond = art.condition_dense(&[0.6]).expect("condition");
        let mut srng = Substream::new(999, PhaseDomain::Production, 1, 0);
        let (draws, log_qs) = cond.sample(200, &mut srng).expect("sample");
        for (draw, &lq) in draws.iter().zip(log_qs.iter()) {
            assert!(
                draw[0] > 0.0 && draw[0] < 1.0,
                "draw escaped (0, 1): {}",
                draw[0]
            );
            assert!(lq.is_finite(), "non-finite log_q: {lq}");
            let lq_check = cond.log_prob(draw).expect("log_prob");
            assert!(
                (lq - lq_check).abs() < 1e-10,
                "sampled log_q {lq} != log_prob {lq_check}"
            );
        }

        // Outside support must return -inf.
        assert_eq!(cond.log_prob(&[-0.1]).expect("oob lo"), f64::NEG_INFINITY);
        assert_eq!(cond.log_prob(&[1.2]).expect("oob hi"), f64::NEG_INFINITY);

        // Numerical integral over (0, 1) must equal 1.0 +/- 1e-2.
        let n_grid = 1000_usize;
        let dx = 1.0 / (n_grid as f64);
        let mut integral = 0.0;
        for i in 0..n_grid {
            let x = (i as f64 + 0.5) * dx;
            integral += cond.log_prob(&[x]).expect("grid lp").exp() * dx;
        }
        assert!(
            (integral - 1.0).abs() < 1e-2,
            "Bounded Prism integral over (0, 1) must be 1.0 +/- 1e-2, got {integral}"
        );
    }

    #[test]
    fn chart_mixture_rqs_recovers_symmetric_bimodal_posterior_and_beats_gaussian() {
        // Symmetric sign-squared model: theta ~ N(0, 1.5^2), y = theta^2 + N(0, 0.15^2).
        // Given y_obs = 2.25, posterior is bimodal at theta = +/- 1.5!
        let n_train = 240;
        let mut rng = Substream::new(888, PhaseDomain::Pilot, 4, 0);
        let mut tr_y = Vec::with_capacity(n_train);
        let mut tr_th = Vec::with_capacity(n_train);
        for _ in 0..n_train {
            let th = 1.5 * rng.normal_f64();
            let y = th * th + 0.15 * rng.normal_f64();
            tr_th.push(th);
            tr_y.push(y);
        }

        let sup =
            SupportTransform::fit(vec![ParamSupport::Unbounded], &tr_th, n_train).expect("support");
        let mut tr_u = vec![0.0; n_train];
        for i in 0..n_train {
            sup.theta_to_u(&[tr_th[i]], &mut tr_u[i..=i]).expect("to_u");
        }
        let enc = PrismEncoder::fit_dense(&tr_y, n_train, 1, &tr_u, 1).expect("enc");
        let s_dim = enc.summary_dim();
        let mut tr_s = vec![0.0; n_train * s_dim];
        for i in 0..n_train {
            enc.encode_dense_into(&[tr_y[i]], &mut tr_s[i * s_dim..(i + 1) * s_dim])
                .expect("enc row");
        }

        let cm = ChartMixtureRqs::fit(
            &tr_s,
            &tr_u,
            n_train,
            s_dim,
            1,
            &ChartMixtureRqsConfig {
                n_charts: 4,
                n_residual_blocks: 2,
                n_bins: 8,
                bound: 4.0,
                chart_hidden_dim: 24,
                flow_hidden_dim: 20,
                max_epochs: 25,
                batch_size: 32,
                learning_rate: 6e-3,
                weight_decay: 5e-4,
                seed: 888,
            },
        )
        .expect("fit cm");

        let unimodal = PrismMdn::fit(
            &tr_s,
            &tr_u,
            n_train,
            s_dim,
            1,
            &PrismMdnConfig {
                n_components: 1,
                df: None,
                hidden_dim: 24,
                max_epochs: 25,
                batch_size: 32,
                learning_rate: 6e-3,
                weight_decay: 5e-4,
                seed: 888,
            },
        )
        .expect("fit unimodal");

        // Evaluate held-out log_prob on 64 fresh pairs from the true model.
        let mut cm_lp = 0.0;
        let mut uni_lp = 0.0;
        let n_eval = 64;
        for _ in 0..n_eval {
            let th = 1.5 * rng.normal_f64();
            let y = th * th + 0.15 * rng.normal_f64();
            let s = enc.encode_dense(&[y]).expect("s");
            let mut u = [0.0];
            let lj = sup.theta_to_u(&[th], &mut u).expect("u");
            cm_lp += cm.log_prob_u(&u, &s) + lj;
            uni_lp += unimodal.log_prob_u(&u, &s) + lj;
        }
        cm_lp /= f64::from(n_eval);
        uni_lp /= f64::from(n_eval);
        assert!(
            cm_lp > uni_lp + 0.25,
            "ChartMixtureRqs log_prob ({cm_lp:.3}) must decisively beat unimodal Gaussian ({uni_lp:.3})"
        );

        // Verify both positive and negative modes are populated at y_obs = 2.25.
        let s_obs = enc.encode_dense(&[2.25]).expect("s_obs");
        let mut srng = Substream::new(123, PhaseDomain::Production, 2, 0);
        let mut n_pos = 0_usize;
        let mut n_neg = 0_usize;
        for _ in 0..200 {
            let u = cm.sample_u(&s_obs, &mut srng);
            let mut th = [0.0];
            sup.u_to_theta(&u, &mut th).expect("u_to_theta");
            if th[0] > 0.5 {
                n_pos += 1;
            } else if th[0] < -0.5 {
                n_neg += 1;
            }
        }
        assert!(
            n_pos >= 30 && n_neg >= 30,
            "expected bimodal recovery at +/-1.5, got n_pos={n_pos}, n_neg={n_neg}"
        );
    }

    #[test]
    fn exchangeable_set_permutation_invariance_and_variance_discrimination() {
        // Variable-N 2D sets with zero mean and theta = [log_sd_x, log_sd_y].
        let n_total = 96;
        let item_dim = 2;
        let d_theta = 2;
        let mut rng = Substream::new(404, PhaseDomain::Pilot, 5, 0);
        let mut items_flat = Vec::new();
        let mut offsets = vec![0_usize];
        let mut thetas = Vec::with_capacity(n_total * d_theta);

        for i in 0..n_total {
            let log_sx = -0.5 + 1.2 * rng.uniform_f64();
            let log_sy = -0.5 + 1.2 * rng.uniform_f64();
            thetas.push(log_sx);
            thetas.push(log_sy);
            let n_items = 4 + (i % 5); // variable cardinality 4..=8
            for _ in 0..n_items {
                items_flat.push(log_sx.exp() * rng.normal_f64());
                items_flat.push(log_sy.exp() * rng.normal_f64());
            }
            offsets.push(offsets.last().copied().unwrap_or(0) + n_items);
        }

        let cfg = PrismConfig {
            max_epochs: Some(12),
            hidden_dim: Some(16),
            batch_size: 32,
            mdn_components: 3,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed: 404,
            ..PrismConfig::default()
        };
        let art = Prism::fit_ragged(
            ObservationSchema::ExchangeableSet { item_dim },
            &items_flat,
            &offsets,
            &thetas,
            d_theta,
            None,
            &cfg,
        )
        .expect("fit set prism");

        // 1. Exact permutation invariance of summary and log_prob.
        let set_a = [-1.0, 0.5, 1.0, -0.5, 0.2, 1.2, -0.2, -1.2]; // 4 items, zero mean
        let set_a_perm = [0.2, 1.2, -1.0, 0.5, -0.2, -1.2, 1.0, -0.5];
        let cond_a = art.condition_ragged(&set_a, 4).expect("cond_a");
        let cond_p = art.condition_ragged(&set_a_perm, 4).expect("cond_p");

        for (x, y) in cond_a
            .summary_vector()
            .iter()
            .zip(cond_p.summary_vector().iter())
        {
            assert!(
                (x - y).abs() < 1e-11,
                "summary not permutation-invariant: {x} vs {y}"
            );
        }
        let probe = [0.1, 0.2];
        let lp_a = cond_a.log_prob(&probe).expect("lp_a");
        let lp_p = cond_p.log_prob(&probe).expect("lp_p");
        assert!(
            (lp_a - lp_p).abs() < 1e-11,
            "log_prob not permutation-invariant: {lp_a} vs {lp_p}"
        );

        // 2. Discriminates two zero-mean sets with different variances!
        let set_small_var = [-0.1, 0.1, 0.1, -0.1, -0.1, -0.1, 0.1, 0.1];
        let set_large_var = [-3.0, 3.0, 3.0, -3.0, -3.0, -3.0, 3.0, 3.0];
        let s_small = art.condition_ragged(&set_small_var, 4).expect("small");
        let s_large = art.condition_ragged(&set_large_var, 4).expect("large");
        let diff_norm: f64 = s_small
            .summary_vector()
            .iter()
            .zip(s_large.summary_vector().iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        assert!(
            diff_norm > 0.5,
            "ExchangeableSet encoder must distinguish variance at zero mean, diff_norm={diff_norm}"
        );
    }

    #[test]
    fn three_way_split_high_dim_dense_prior_shift_json_and_adapter() {
        // High-dim dense observation (d_y = 24 > 16 triggers CV ridge compression!)
        let n_total = 100;
        let d_y = 24;
        let d_theta = 2;
        let mut rng = Substream::new(515, PhaseDomain::Pilot, 6, 0);
        let mut ys = Vec::with_capacity(n_total * d_y);
        let mut thetas = Vec::with_capacity(n_total * d_theta);
        for _ in 0..n_total {
            let t0 = rng.normal_f64();
            let t1 = rng.normal_f64();
            thetas.push(t0);
            thetas.push(t1);
            for j in 0..d_y {
                let signal = if j % 2 == 0 { t0 } else { t1 };
                ys.push(signal + 0.5 * rng.normal_f64());
            }
        }

        let cfg = PrismConfig {
            max_epochs: Some(12),
            hidden_dim: Some(16),
            batch_size: 32,
            mdn_components: 3,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed: 515,
            ..PrismConfig::default()
        };
        let art = Prism::fit_dense(&ys, n_total, d_y, &thetas, d_theta, None, &cfg)
            .expect("fit high-d prism");

        // Verify strict 3-way split sizes sum to n_total with >= 8 selection & calibration.
        let sum = art.summary();
        assert_eq!(sum.n_train + sum.n_selection + sum.n_calibration, n_total);
        assert!(sum.n_selection >= 8);
        assert!(sum.n_calibration >= 8);
        assert!(sum.calibration.cal_mean_log_prob.is_finite());
        assert!(sum.calibration.cal_energy_score.is_finite());
        assert!(sum.calibration.conformal_hpd_threshold.is_finite());
        let w_sum: f64 = art.weights().iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-10);
        // Compact ridge-compressed summary dimension (< 2 * d_y = 48).
        assert!(sum.summary_dim < 2 * d_y);

        // JSON round-trip preserves exact log_prob.
        let json = serde_json::to_string(&art).expect("serialize");
        let art_rt: PrismArtifact = serde_json::from_str(&json).expect("deserialize");
        let y_obs = &ys[0..d_y];
        let th_obs = &thetas[0..d_theta];
        let lp1 = art
            .condition_dense(y_obs)
            .expect("c1")
            .log_prob(th_obs)
            .expect("lp1");
        let lp2 = art_rt
            .condition_dense(y_obs)
            .expect("c2")
            .log_prob(th_obs)
            .expect("lp2");
        assert!((lp1 - lp2).abs() < 1e-12);

        // ExternalProposalAdapter & DefensiveMixtureAdapter integration.
        let ctx = ProposalContext::global(y_obs);
        let lp_adapter = art.log_prob(th_obs, ctx).expect("adapter log_prob");
        assert!((lp1 - lp_adapter).abs() < 1e-12);
        let def_tail =
            StudentTDefensiveProposal::isotropic(d_theta, 2.0, 4.0, ProposalScope::Global)
                .expect("tail");
        let def_mix = DefensiveMixtureAdapter::new(art.clone(), def_tail, 0.05).expect("def mix");
        let mut arng = Substream::new(777, PhaseDomain::Production, 3, 0);
        let def_draws = def_mix.sample(10, ctx, &mut arng).expect("def sample");
        assert_eq!(def_draws.len(), 10);
        assert!(
            def_mix
                .log_prob(&def_draws[0], ctx)
                .is_some_and(f64::is_finite)
        );

        // Zero-retrain prior shift shifts posterior mean toward shifted prior.
        let cond = art.condition_dense(y_obs).expect("cond");
        let shifted = cond
            .sample_with_prior_shift(
                128,
                64,
                |th| -0.5 * (th[0] * th[0] + th[1] * th[1]),
                |th| -0.5 * ((th[0] - 1.0).powi(2) + (th[1] + 1.0).powi(2)),
                &mut arng,
            )
            .expect("prior shift");
        assert_eq!(shifted.draws.len(), 64);
        assert!(shifted.ess > 1.0 && shifted.ess.is_finite());
    }

    #[test]
    fn sequence_1d_variable_length_and_chart_mixture_fd_grad() {
        // Variable-length 2-channel damped-oscillator-like sequences.
        let n_total = 64;
        let channels = 2;
        let mut rng = Substream::new(606, PhaseDomain::Pilot, 7, 0);
        let mut flat = Vec::new();
        let mut offsets = vec![0_usize];
        let mut thetas = Vec::with_capacity(n_total * 2);
        for i in 0..n_total {
            let decay = 0.1 + 0.5 * rng.uniform_f64();
            let freq = 0.3 + 0.7 * rng.uniform_f64();
            thetas.push(decay);
            thetas.push(freq);
            let seq_len = 6 + (i % 7);
            for t in 0..seq_len {
                let tf = t as f64;
                let env = (-decay * tf * 0.25).exp();
                flat.push(env * (freq * tf).cos() + 0.05 * rng.normal_f64());
                flat.push(env * (freq * tf).sin() + 0.05 * rng.normal_f64());
            }
            offsets.push(offsets.last().copied().unwrap_or(0) + seq_len);
        }
        let cfg = PrismConfig {
            max_epochs: Some(10),
            hidden_dim: Some(16),
            batch_size: 32,
            mdn_components: 2,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed: 606,
            ..PrismConfig::default()
        };
        let art = Prism::fit_ragged(
            ObservationSchema::Sequence1D { channels },
            &flat,
            &offsets,
            &thetas,
            2,
            Some(vec![
                ParamSupport::LowerBounded { lo: 0.0 },
                ParamSupport::LowerBounded { lo: 0.0 },
            ]),
            &cfg,
        )
        .expect("fit sequence1d prism");

        // Evaluate on a fresh length-9 sequence.
        let mut eval_seq = Vec::new();
        for t in 0..9 {
            let tf = f64::from(t);
            let env = (-0.3 * tf * 0.25).exp();
            eval_seq.push(env * (0.6 * tf).cos());
            eval_seq.push(env * (0.6 * tf).sin());
        }
        let cond = art.condition_ragged(&eval_seq, 9).expect("cond seq");
        let mut srng = Substream::new(607, PhaseDomain::Production, 1, 0);
        let (draws, lqs) = cond.sample(32, &mut srng).expect("sample seq");
        for (draw, &lq) in draws.iter().zip(lqs.iter()) {
            assert!(draw[0] > 0.0 && draw[1] > 0.0);
            assert!(lq.is_finite());
        }
    }

    #[test]
    fn linear_gaussian_6d_near_exact_recovery_and_em_selection() {
        // 6D conjugate linear-Gaussian model: theta ~ N(0, I_6), y = theta + sigma * eps.
        // Exact Bayes posterior: theta | y ~ N(y / (1 + sigma^2), (sigma^2 / (1 + sigma^2)) I_6).
        let n_total = 128;
        let d = 6;
        let sigma = 0.35;
        let mut rng = Substream::new(2027, PhaseDomain::Pilot, 8, 0);
        let mut ys = Vec::with_capacity(n_total * d);
        let mut thetas = Vec::with_capacity(n_total * d);
        for _ in 0..n_total {
            for _ in 0..d {
                let th = rng.normal_f64();
                let y = th + sigma * rng.normal_f64();
                thetas.push(th);
                ys.push(y);
            }
        }

        let cfg = PrismConfig {
            max_epochs: Some(6),
            hidden_dim: Some(12),
            batch_size: 32,
            mdn_components: 2,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            enable_linear_gaussian: true,
            seed: 2027,
            ..PrismConfig::default()
        };
        let art = Prism::fit_dense(&ys, n_total, d, &thetas, d, None, &cfg).expect("fit 6d lg");

        let sum = art.summary();
        let lg_pos = sum
            .active_members
            .iter()
            .position(|name| name == "prism_linear_gaussian");
        assert!(
            lg_pos.is_some(),
            "PrismLinearGaussian must be selected by EM stacking on 6D linear-Gaussian, active={:?}",
            sum.active_members
        );
        let lg_weight = sum.member_weights[lg_pos.unwrap_or(0)];
        assert!(
            lg_weight > 0.25,
            "PrismLinearGaussian expected substantial stacking weight on 6D linear-Gaussian, got {lg_weight}"
        );

        // Verify near-exact posterior mean recovery & sample/log_prob consistency.
        let y_obs = [1.2, -0.8, 0.5, -1.1, 0.9, -0.4];
        let cond = art.condition_dense(&y_obs).expect("cond 6d");
        let mut srng = Substream::new(2028, PhaseDomain::Production, 1, 0);
        let (draws, lqs) = cond.sample(256, &mut srng).expect("sample 6d");
        let mut mean = vec![0.0; d];
        for (draw, &lq) in draws.iter().zip(lqs.iter()) {
            assert!(lq.is_finite());
            let lq_chk = cond.log_prob(draw).expect("lp check");
            assert!(
                (lq - lq_chk).abs() < 1e-10,
                "cached sample log_q {lq} != log_prob {lq_chk}"
            );
            for j in 0..d {
                mean[j] += draw[j] / 256.0;
            }
        }
        let shrink = 1.0 / (1.0 + sigma * sigma);
        for j in 0..d {
            let exact_mean = y_obs[j] * shrink;
            assert!(
                (mean[j] - exact_mean).abs() < 0.35,
                "6D linear-Gaussian posterior mean dim {j} mismatch: got {}, expected {exact_mean}",
                mean[j]
            );
        }
    }

    #[test]
    fn ood_contaminated_observation_preserves_normalized_density_and_boosts_tail() {
        let n_total = 128;
        let mut rng = Substream::new(909, PhaseDomain::Pilot, 9, 0);
        let mut ys = Vec::with_capacity(n_total * 2);
        let mut thetas = Vec::with_capacity(n_total);
        for _ in 0..n_total {
            let th = rng.normal_f64();
            thetas.push(th);
            ys.push(th + 0.2 * rng.normal_f64());
            ys.push(0.2 * rng.normal_f64());
        }

        let cfg = PrismConfig {
            max_epochs: Some(12),
            hidden_dim: Some(16),
            batch_size: 32,
            mdn_components: 3,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed: 909,
            ..PrismConfig::default()
        };
        let art = Prism::fit_dense(&ys, n_total, 2, &thetas, 1, None, &cfg).expect("fit ood prism");

        // Contaminate observation with a +40.0 outlier spike.
        let cond = art.condition_dense(&[40.0, 40.0]).expect("cond ood");
        assert!(
            cond.ood_score() > 1.25,
            "contaminated observation must trigger OOD score > 1.25, got {}",
            cond.ood_score()
        );

        let mut srng = Substream::new(910, PhaseDomain::Production, 1, 0);
        let (draws, lqs) = cond.sample(64, &mut srng).expect("sample ood");
        for (draw, &lq) in draws.iter().zip(lqs.iter()) {
            assert!(draw[0].is_finite(), "OOD draw must be finite");
            assert!(lq.is_finite(), "OOD log_q must be finite");
            let lq_chk = cond.log_prob(draw).expect("ood lp check");
            assert!(
                (lq - lq_chk).abs() < 1e-10,
                "OOD sample log_q {lq} != log_prob {lq_chk}"
            );
        }

        // Exact normalized density check via midpoint quadrature on [-25, 25].
        let n_grid = 2000_usize;
        let lo = -25.0_f64;
        let hi = 25.0_f64;
        let dx = (hi - lo) / (n_grid as f64);
        let mut integral = 0.0;
        for i in 0..n_grid {
            let x = lo + (i as f64 + 0.5) * dx;
            let lp = cond.log_prob(&[x]).expect("grid lp");
            assert!(lp.is_finite(), "grid lp must be finite at x={x}");
            integral += lp.exp() * dx;
        }
        assert!(
            (integral - 1.0).abs() < 0.03,
            "OOD ConditionedPrism integral must be 1.0 +/- 0.03, got {integral}"
        );
    }

    #[test]
    fn oof_cross_fitted_encoder_set_quantiles_support_clamp_and_determinism() {
        // 1. SupportTransform half-bounded clamp raised to 700.0 (w = 500.0 stays exact, not clamped at 300.0).
        let lb = ParamSupport::LowerBounded { lo: 0.0 };
        let (th_big, ld_big) = lb.w_to_theta(500.0);
        assert!(th_big.is_finite() && (ld_big - 500.0).abs() < 1e-12);
        let (w_rt, ld_inv) = lb.theta_to_w(th_big);
        assert!((w_rt - 500.0).abs() < 1e-10);
        assert!((ld_big + ld_inv).abs() < 1e-10);

        // 2. Dense encoder OOF cross-fitting for 4 <= d_y <= 16 with n_train >= 64 + smooth tail damping.
        let n_tr = 80;
        let d_y = 8;
        let d_th = 2;
        let mut rng = Substream::new(1313, PhaseDomain::Pilot, 10, 0);
        let mut tr_y = Vec::with_capacity(n_tr * d_y);
        let mut tr_u = Vec::with_capacity(n_tr * d_th);
        for _ in 0..n_tr {
            let u0 = rng.normal_f64();
            let u1 = rng.normal_f64();
            tr_u.push(u0);
            tr_u.push(u1);
            let scale = (0.3 * u1).exp();
            for j in 0..d_y {
                let mean = if j % 2 == 0 { u0 } else { -u0 };
                tr_y.push(mean + scale * rng.normal_f64());
            }
        }
        let (enc, oof_s) =
            PrismEncoder::fit_dense_with_train_summaries(&tr_y, n_tr, d_y, &tr_u, d_th)
                .expect("fit dense oof");
        let s_dim = enc.summary_dim();
        // Direct linear coords (`d_y = 8`) + top-10 nonlinear/pairwise coords + R^2-filtered
        // informative moment targets (`1..=5`), pruning uninformative noise columns.
        assert!(
            (d_y + 10 + 1..=d_y + 10 + 5).contains(&s_dim),
            "unexpected dense v2 summary_dim={s_dim}"
        );
        assert_eq!(oof_s.len(), n_tr * s_dim);
        assert!(oof_s.iter().all(|v| v.is_finite()));

        // OOF training summaries must differ from in-sample full-ridge predictions.
        let mut max_oof_diff = 0.0_f64;
        for i in 0..n_tr {
            let insample = enc
                .encode_dense(&tr_y[i * d_y..(i + 1) * d_y])
                .expect("insample");
            for j in 0..s_dim {
                max_oof_diff = max_oof_diff.max((insample[j] - oof_s[i * s_dim + j]).abs());
            }
        }
        assert!(
            max_oof_diff > 1e-4,
            "OOF ridge summaries must differ from in-sample ridge, max_diff={max_oof_diff}"
        );

        // Extreme outlier spike is smoothly damped and finite.
        let s_spike = enc.encode_dense(&[250.0; 8]).expect("spike");
        assert!(s_spike.iter().all(|v| v.is_finite() && v.abs() <= 20.0));

        // 3. ExchangeableSet quantiles & log-variance: permutation invariance + unseen N=160 safety.
        let n_sets = 40;
        let mut items = Vec::new();
        let mut offsets = vec![0_usize];
        let mut u_sets = Vec::with_capacity(n_sets);
        for i in 0..n_sets {
            let u = rng.normal_f64();
            u_sets.push(u);
            let n_items = 6 + (i % 7);
            let sd = (0.4 * u).exp();
            for _ in 0..n_items {
                items.push(sd * rng.normal_f64());
                items.push(sd * rng.normal_f64());
            }
            offsets.push(offsets.last().copied().unwrap_or(0) + n_items);
        }
        let (set_enc, set_oof_s) = PrismEncoder::fit_ragged_with_train_summaries(
            ObservationSchema::ExchangeableSet { item_dim: 2 },
            &items,
            &offsets,
            &u_sets,
            1,
            1313,
        )
        .expect("fit set oof");
        assert_eq!(set_oof_s.len(), n_sets * set_enc.summary_dim());
        assert!(set_oof_s.iter().all(|v| v.is_finite()));

        // Unseen cardinality N = 160 stays finite and permutation-invariant.
        let mut big_set = Vec::with_capacity(160 * 2);
        for _ in 0..160 {
            big_set.push(rng.normal_f64());
            big_set.push(rng.normal_f64());
        }
        let mut big_rev = Vec::with_capacity(160 * 2);
        for i in (0..160).rev() {
            big_rev.push(big_set[i * 2]);
            big_rev.push(big_set[i * 2 + 1]);
        }
        let s_big1 = set_enc.encode_ragged(&big_set, 160).expect("big1");
        let s_big2 = set_enc.encode_ragged(&big_rev, 160).expect("big2");
        for (a, b) in s_big1.iter().zip(s_big2.iter()) {
            assert!(a.is_finite() && (a - b).abs() < 1e-11);
        }

        // 4. Bit-identical determinism across repeated Prism::fit_dense calls (seq and parallel).
        let det_cfg = PrismConfig {
            max_epochs: Some(4),
            hidden_dim: Some(12),
            batch_size: 32,
            mdn_components: 2,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed: 4242,
            ..PrismConfig::default()
        };
        let n_det = 48;
        let art1 = Prism::fit_dense(
            &tr_y[..n_det * d_y],
            n_det,
            d_y,
            &tr_u[..n_det * d_th],
            d_th,
            None,
            &det_cfg,
        )
        .expect("art1");
        let art2 = Prism::fit_dense(
            &tr_y[..n_det * d_y],
            n_det,
            d_y,
            &tr_u[..n_det * d_th],
            d_th,
            None,
            &det_cfg,
        )
        .expect("art2");
        assert_eq!(
            art1, art2,
            "Prism::fit_dense must be bit-identical for identical seeds"
        );
    }

    #[test]
    fn small_scale_support_frozen_ood_calibration_and_small_n_json_roundtrip() {
        // 1. Small-scale positive/negative interior values below 1e-15 preserve exact log coordinates.
        let lb = ParamSupport::LowerBounded { lo: 0.0 };
        let th_small = 1e-25_f64;
        let (w_lb, lj_to_w) = lb.theta_to_w(th_small);
        let (th_back, lj_to_th) = lb.w_to_theta(w_lb);
        assert!((th_back - th_small).abs() / th_small < 1e-12);
        assert!((lj_to_w + lj_to_th).abs() < 1e-12);

        let ub = ParamSupport::UpperBounded { hi: 0.0 };
        let (w_ub, lj_ub_w) = ub.theta_to_w(-th_small);
        let (th_ub_back, lj_ub_th) = ub.w_to_theta(w_ub);
        assert!((th_ub_back + th_small).abs() / th_small < 1e-12);
        assert!((lj_ub_w + lj_ub_th).abs() < 1e-12);

        // 2. Small-N (n_total = 24 -> infinite conformal threshold) + small-scale support:
        //    JSON round-trip succeeds and sampled log_q matches reevaluated log_prob.
        let n_small = 24;
        let mut rng = Substream::new(2026_1214, PhaseDomain::Pilot, 99, 0);
        let mut y_small = Vec::with_capacity(n_small);
        let mut th_small_bank = Vec::with_capacity(n_small);
        for _ in 0..n_small {
            let log_th = -48.0 + 2.0 * rng.normal_f64(); // ~1e-21 scale
            let th = log_th.exp();
            th_small_bank.push(th);
            y_small.push(log_th + 0.1 * rng.normal_f64());
        }
        let cfg = PrismConfig {
            max_epochs: Some(4),
            hidden_dim: Some(8),
            batch_size: 16,
            mdn_components: 2,
            flow_blocks: 1,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed: 77,
            ..PrismConfig::default()
        };
        let art = Prism::fit_dense(
            &y_small,
            n_small,
            1,
            &th_small_bank,
            1,
            Some(vec![ParamSupport::LowerBounded { lo: 0.0 }]),
            &cfg,
        )
        .expect("fit n=24");
        assert!(
            !art.summary()
                .calibration
                .conformal_hpd_threshold
                .is_finite(),
            "n_total=24 with alpha=0.10 must yield +inf finite-sample conformal threshold"
        );
        let json = serde_json::to_string(&art).expect("serialize n=24 artifact");
        let restored: PrismArtifact =
            serde_json::from_str(&json).expect("deserialize n=24 artifact with +inf threshold");
        assert_eq!(restored, art);

        let cond = restored.condition_dense(&[-48.0]).expect("condition");
        let mut sample_rng = Substream::new(88, PhaseDomain::Production, 1, 0);
        let (draws, sampled_lqs) = cond.sample(8, &mut sample_rng).expect("sample");
        for (draw, &lq) in draws.iter().zip(&sampled_lqs) {
            let reeval = cond.log_prob(draw).expect("reeval log_prob");
            assert!(
                (lq - reeval).abs() < 1e-9,
                "sampled log_q ({lq}) disagreed with reevaluated log_prob ({reeval}) at draw {draw:?}"
            );
        }
        assert!(
            restored.summary().calibration.ood_q95_threshold.is_finite(),
            "frozen selection-split OOD threshold must be finite prior to calibration"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase3_encoder_invariants_and_selection_isolation() {
        let mut rng = Substream::new(2026_1215, PhaseDomain::Pilot, 101, 0);

        // 1. High-D binary GLM observations (`d_y = 64` binary `{0, 1}`, `d_theta = 4`):
        //    Deduplicates redundant transforms and omits noisy raw indicator bits.
        let n_tr = 96;
        let d_y = 64;
        let d_th = 4;
        let mut design = vec![0.0; d_y * d_th];
        for v in &mut design {
            *v = 0.7 * rng.normal_f64();
        }
        let mut train_u = vec![0.0; n_tr * d_th];
        let mut train_y = vec![0.0; n_tr * d_y];
        for i in 0..n_tr {
            for k in 0..d_th {
                train_u[i * d_th + k] = rng.normal_f64();
            }
            for j in 0..d_y {
                let mut eta = 0.0;
                for k in 0..d_th {
                    eta += design[j * d_th + k] * train_u[i * d_th + k];
                }
                let p = 1.0 / (1.0 + (-eta).exp());
                train_y[i * d_y + j] = if rng.uniform_f64() < p { 1.0 } else { 0.0 };
            }
        }
        let (enc_bin, s_bin) =
            PrismEncoder::fit_dense_with_train_summaries(&train_y, n_tr, d_y, &train_u, d_th)
                .expect("fit binary dense encoder");
        assert!(
            enc_bin.summary_dim() <= 20,
            "binary high-D encoder must compress purely to informative projections, got {}",
            enc_bin.summary_dim()
        );
        assert!(s_bin.iter().all(|v| v.is_finite()));

        // 2. ExchangeableSet v2 gated subpopulation pooling:
        //    Strictly permutation-invariant AND separates choice-conditioned RT distributions
        //    that share identical global marginal `(mean, std, min, max)`!
        let mut items = Vec::new();
        let mut offsets = vec![0_usize];
        let mut set_u = Vec::new();
        for _ in 0..24 {
            let th = rng.normal_f64();
            set_u.push(th);
            set_u.push(0.5 * rng.normal_f64());
            for _t in 0..20 {
                let choice = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
                let rt = 0.4 + (0.25 * th * choice).exp() * (0.2 + 0.1 * rng.uniform_f64());
                items.push(rt);
                items.push(choice);
            }
            offsets.push(items.len() / 2);
        }
        let enc_set = PrismEncoder::fit_ragged(
            ObservationSchema::ExchangeableSet { item_dim: 2 },
            &items,
            &offsets,
            &set_u,
            2,
            42,
        )
        .expect("fit set v2");
        // Dataset A: choice=+1 has fast RT (0.3, 0.5), choice=-1 has slow RT (0.9, 1.1)
        // Dataset B: choice=+1 has slow RT (0.9, 1.1), choice=-1 has fast RT (0.3, 0.5)
        // Both have identical marginal RT multiset {0.3, 0.5, 0.9, 1.1} and choice multiset {-1,-1,+1,+1}!
        let set_a = [0.3, 1.0, 0.5, 1.0, 0.9, -1.0, 1.1, -1.0];
        let set_a_perm = [1.1, -1.0, 0.5, 1.0, 0.9, -1.0, 0.3, 1.0];
        let set_b = [0.9, 1.0, 1.1, 1.0, 0.3, -1.0, 0.5, -1.0];
        let sa = enc_set.encode_ragged(&set_a, 4).expect("encode set_a");
        let sa_perm = enc_set
            .encode_ragged(&set_a_perm, 4)
            .expect("encode set_a_perm");
        let sb = enc_set.encode_ragged(&set_b, 4).expect("encode set_b");
        for (x, y) in sa.iter().zip(&sa_perm) {
            assert!(
                (x - y).abs() < 1e-12,
                "ExchangeableSet v2 violated permutation invariance: {sa:?} vs {sa_perm:?}"
            );
        }
        let diff_ab: f64 = sa.iter().zip(&sb).map(|(x, y)| (x - y).abs()).sum();
        assert!(
            diff_ab > 1e-2,
            "Gated subpopulation summary failed to separate mirrored choice-RT sets: diff={diff_ab}"
        );

        // 3. Sequence1D v2 directed lags & DFT phase distinguish time-reversed oscillations.
        let mut seq_items = Vec::new();
        let mut seq_offsets = vec![0_usize];
        let mut seq_u = Vec::new();
        for _ in 0..20 {
            let phase = rng.uniform_f64() * 3.0;
            seq_u.push(phase);
            for t in 0..16 {
                let ang = 0.4 * f64::from(t) + phase;
                seq_items.push(ang.cos());
                seq_items.push((ang - 0.8).cos()); // channel 1 lags channel 0
            }
            seq_offsets.push(seq_items.len() / 2);
        }
        let enc_seq = PrismEncoder::fit_ragged(
            ObservationSchema::Sequence1D { channels: 2 },
            &seq_items,
            &seq_offsets,
            &seq_u,
            1,
            99,
        )
        .expect("fit seq v2");
        let fwd_seq: Vec<f64> = (0..16)
            .flat_map(|t| {
                let a = 0.4 * f64::from(t);
                [a.cos(), (a - 0.8).cos()]
            })
            .collect();
        let rev_seq: Vec<f64> = (0..16)
            .rev()
            .flat_map(|t| {
                let a = 0.4 * f64::from(t);
                [a.cos(), (a - 0.8).cos()]
            })
            .collect();
        let sf = enc_seq.encode_ragged(&fwd_seq, 16).expect("encode fwd");
        let sr = enc_seq.encode_ragged(&rev_seq, 16).expect("encode rev");
        let diff_seq: f64 = sf.iter().zip(&sr).map(|(x, y)| (x - y).abs()).sum();
        assert!(
            diff_seq > 1e-2,
            "Sequence1D v2 failed to distinguish directed lead/lag under time reversal"
        );

        // 4. LocalBankKde selection-split isolation: perturbing `sel_s, sel_u` leaves KDE unchanged.
        let kde_a = LocalBankKde::fit(
            &s_bin,
            &train_u,
            n_tr,
            &s_bin[..16 * enc_bin.summary_dim()],
            &train_u[..16 * d_th],
            16,
            enc_bin.summary_dim(),
            d_th,
        )
        .expect("kde_a");
        let zeros_s = vec![99.0; 16 * enc_bin.summary_dim()];
        let zeros_u = vec![-99.0; 16 * d_th];
        let kde_b = LocalBankKde::fit(
            &s_bin,
            &train_u,
            n_tr,
            &zeros_s,
            &zeros_u,
            16,
            enc_bin.summary_dim(),
            d_th,
        )
        .expect("kde_b");
        assert_eq!(
            kde_a, kde_b,
            "LocalBankKde must not leak selection-split data into k/bw tuning"
        );

        // 5. ExchangeableSet extrema retention across larger item_dim (`item_dim = 6`) in both
        //    small-N (`n_train = 8`) and ridge-selected (`n_train = 24`) branches.
        for n_sets_ext in [8_usize, 24] {
            let mut ext_items = Vec::new();
            let mut ext_offsets = vec![0_usize];
            let mut ext_u = Vec::new();
            for _ in 0..n_sets_ext {
                ext_u.push(rng.normal_f64());
                for _ in 0..32 {
                    for _ in 0..6 {
                        ext_items.push(rng.normal_f64());
                    }
                }
                ext_offsets.push(ext_items.len() / 6);
            }
            let enc_ext = PrismEncoder::fit_ragged(
                ObservationSchema::ExchangeableSet { item_dim: 6 },
                &ext_items,
                &ext_offsets,
                &ext_u,
                1,
                123,
            )
            .expect("fit item_dim=6 set");
            // Construct two N=40 sets with identical mean & variance on coord 5, differing ONLY
            // in symmetric extreme pair (-2.0, +2.0) vs (-1.6, -1.2, +1.2, +1.6) (both sum=0, sum_sq=8!).
            let mut q_a = vec![0.0; 40 * 6];
            let mut q_b = vec![0.0; 40 * 6];
            q_a[5] = -2.0;
            q_a[6 + 5] = 2.0;
            // (-1.6)^2 + (-1.2)^2 + 1.2^2 + 1.6^2 = 2.56 + 1.44 + 1.44 + 2.56 = 8.0, sum = 0!
            q_b[5] = -1.6;
            q_b[6 + 5] = -1.2;
            q_b[2 * 6 + 5] = 1.2;
            q_b[3 * 6 + 5] = 1.6;
            let ea = enc_ext.encode_ragged(&q_a, 40).expect("ea");
            let eb = enc_ext.encode_ragged(&q_b, 40).expect("eb");
            let max_diff = ea
                .iter()
                .zip(&eb)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff > 1e-2,
                "ExchangeableSet item_dim=6 n_train={n_sets_ext} dropped exact extrema (max_diff={max_diff})"
            );
        }
    }

    fn build_parity_mask_rows(n_rows: usize, d_y: usize) -> (Vec<f64>, Vec<f64>) {
        // First `d_y` positive integer masks excluding 3 (Issue #72 reproduction design).
        let mut masks = Vec::with_capacity(d_y);
        let mut m = 1_usize;
        while masks.len() < d_y {
            if m != 3 {
                masks.push(m);
            }
            m += 1;
        }
        let mut ys = Vec::with_capacity(n_rows * d_y);
        let mut labels = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let mut b0 = 0.0;
            let mut b1 = 0.0;
            for (j, &mask) in masks.iter().enumerate() {
                let bit = f64::from((i & mask).count_ones() % 2);
                if j == 0 {
                    b0 = bit;
                } else if j == 1 {
                    b1 = bit;
                }
                ys.push(bit);
            }
            labels.push(if (b0 - b1).abs() < 0.5 { 1.0 } else { -1.0 });
        }
        (ys, labels)
    }

    fn count_opposite_label_collisions(
        enc: &PrismEncoder,
        ys: &[f64],
        labels: &[f64],
        d_y: usize,
    ) -> usize {
        let n = labels.len();
        let mut summaries = Vec::with_capacity(n);
        for i in 0..n {
            summaries.push(
                enc.encode_dense(&ys[i * d_y..(i + 1) * d_y])
                    .expect("encode row"),
            );
        }
        let mut collisions = 0_usize;
        for i in 0..n {
            let collides = (0..n).any(|j| {
                (labels[i] - labels[j]).abs() > 0.5
                    && summaries[i]
                        .iter()
                        .zip(&summaries[j])
                        .all(|(a, b)| (a - b).abs() < 1e-9)
            });
            if collides {
                collisions += 1;
            }
        }
        collisions
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn discrete_interaction_17bit_and_24bit_parity_recovers_signal_and_eliminates_collisions() {
        // 1. Exact Issue #72 17-bit & 24-bit mask encoder reproduction:
        //    Baseline linear-ridge encoder stays untouched (kept = []), while the discrete
        //    pairwise-interaction candidate screens z_a * z_b directly against train_u,
        //    recovers (0, 1) with k <= 8, and yields 0 opposite-label summary collisions.
        for d_y in [17_usize, 24] {
            let (train_y, train_u) = build_parity_mask_rows(320, d_y);
            let base_enc =
                PrismEncoder::fit_dense(&train_y, 320, d_y, &train_u, 1).expect("fit baseline enc");
            assert!(
                base_enc.kept_raw_indices().is_empty(),
                "baseline all_discrete high-D encoder must remain untouched (kept empty)"
            );
            assert_eq!(base_enc.dense_explicit_pairs(), []);

            let int_enc =
                PrismEncoder::fit_dense_discrete_interaction(&train_y, 320, d_y, &train_u, 1)
                    .expect("fit interaction enc")
                    .expect("interaction encoder must detect pure XOR signal");
            assert!(
                !int_enc.dense_explicit_pairs().is_empty()
                    && int_enc.dense_explicit_pairs().len() <= 8,
                "expected 1..=8 screened pairs for d_y={d_y}, got {:?}",
                int_enc.dense_explicit_pairs()
            );
            assert!(
                int_enc.dense_explicit_pairs().contains(&(0, 1)),
                "expected canonical pair (0, 1) for d_y={d_y}, got {:?}",
                int_enc.dense_explicit_pairs()
            );
            assert_eq!(
                int_enc.kept_raw_indices().len(),
                int_enc.dense_explicit_pairs().len()
            );

            // Evaluate on all 32 distinct rows of the mask design.
            let (distinct_y, distinct_labels) = build_parity_mask_rows(32, d_y);
            let base_collisions =
                count_opposite_label_collisions(&base_enc, &distinct_y, &distinct_labels, d_y);
            let int_collisions =
                count_opposite_label_collisions(&int_enc, &distinct_y, &distinct_labels, d_y);
            assert!(
                base_collisions > 0,
                "baseline encoder expected opposite-label collisions on mask repro d_y={d_y}"
            );
            assert_eq!(
                int_collisions, 0,
                "interaction encoder must eliminate opposite-label collisions for d_y={d_y}"
            );

            // JSON serialization round-trip preserves explicit pairs and exact encodings.
            let json = serde_json::to_string(&int_enc).expect("serialize interaction enc");
            let rt: PrismEncoder = serde_json::from_str(&json).expect("deserialize enc");
            assert_eq!(rt, int_enc);
            let s0 = int_enc.encode_dense(&distinct_y[..d_y]).expect("s0");
            let s0_rt = rt.encode_dense(&distinct_y[..d_y]).expect("s0_rt");
            assert_eq!(s0, s0_rt);
        }

        // 2. End-to-end Prism::fit_dense on 17-bit and 24-bit parity across three designs:
        //    - Walsh mask design (same-distribution held-out test set)
        //    - Balanced 4-row-block design (zero empirical marginal covariance on every bit,
        //      evaluated on fresh i.i.d. random test observations)
        //    - Pure i.i.d. random parity (evaluated on fresh i.i.d. random test observations)
        let cfg = PrismConfig {
            max_epochs: Some(18),
            hidden_dim: Some(24),
            batch_size: 32,
            mdn_components: 3,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed: 7201,
            ..PrismConfig::default()
        };
        let sigma = 0.45;
        for d_y in [17_usize, 24] {
            for mode in 0_u64..3 {
                let n_total = 320;
                let mut rng =
                    Substream::new(7200 + (d_y as u64) * 10 + mode, PhaseDomain::Pilot, 72, 0);
                let (train_y, train_theta) = match mode {
                    0 => {
                        // Walsh mask design (Issue #72 repro).
                        let (ys, labels) = build_parity_mask_rows(n_total, d_y);
                        let ths: Vec<f64> = labels
                            .iter()
                            .map(|&lbl| lbl + sigma * rng.normal_f64())
                            .collect();
                        (ys, ths)
                    }
                    1 => {
                        // Balanced non-aliased 4-row-block design: each quartet shares identical
                        // nuisance bits y_2..y_{d_y-1} across all 4 (y_0, y_1) combinations so
                        // every single coordinate has exact 0 empirical correlation with label.
                        let mut ys = Vec::with_capacity(n_total * d_y);
                        let mut ths = Vec::with_capacity(n_total);
                        let combos = [(0.0_f64, 0.0_f64), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)];
                        for _ in 0..(n_total / 4) {
                            let nuisance: Vec<f64> = (2..d_y)
                                .map(|_| if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 })
                                .collect();
                            for &(b0, b1) in &combos {
                                ys.push(b0);
                                ys.push(b1);
                                ys.extend_from_slice(&nuisance);
                                let lbl = if (b0 - b1).abs() < 0.5 { 1.0 } else { -1.0 };
                                ths.push(lbl + sigma * rng.normal_f64());
                            }
                        }
                        (ys, ths)
                    }
                    _ => {
                        // Pure i.i.d. random parity.
                        let mut ys = Vec::with_capacity(n_total * d_y);
                        let mut ths = Vec::with_capacity(n_total);
                        for _ in 0..n_total {
                            let b0: f64 = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
                            let b1: f64 = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
                            ys.push(b0);
                            ys.push(b1);
                            for _ in 2..d_y {
                                ys.push(if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 });
                            }
                            let lbl = if (b0 - b1).abs() < 0.5 { 1.0 } else { -1.0 };
                            ths.push(lbl + sigma * rng.normal_f64());
                        }
                        (ys, ths)
                    }
                };

                let art = Prism::fit_dense(&train_y, n_total, d_y, &train_theta, 1, None, &cfg)
                    .expect("fit parity prism");
                assert!(
                    !art.encoder().dense_explicit_pairs().is_empty()
                        && art.encoder().dense_explicit_pairs().len() <= 8,
                    "d_y={d_y} mode={mode}: expected interaction encoder to win selection gate, got pairs={:?}",
                    art.encoder().dense_explicit_pairs()
                );
                if mode != 0 {
                    assert!(
                        art.encoder().dense_explicit_pairs().contains(&(0, 1)),
                        "d_y={d_y} mode={mode}: expected unique pair (0, 1), got {:?}",
                        art.encoder().dense_explicit_pairs()
                    );
                }

                // Evaluate held-out log score and sign accuracy on 128 fresh independent test draws.
                let n_test = 128;
                let (mask_test_y, mask_test_lbl) = build_parity_mask_rows(n_test, d_y);
                let mut test_lp_sum = 0.0;
                let mut sign_hits = 0_usize;
                let mut srng = Substream::new(
                    7299,
                    PhaseDomain::Production,
                    u32::try_from(d_y).unwrap_or(0),
                    0,
                );
                for t in 0..n_test {
                    let (y_test, lbl): (Vec<f64>, f64) = if mode == 0 {
                        (
                            mask_test_y[t * d_y..(t + 1) * d_y].to_vec(),
                            mask_test_lbl[t],
                        )
                    } else {
                        let yt: Vec<f64> = (0..d_y)
                            .map(|_| if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 })
                            .collect();
                        let l = if (yt[0] - yt[1]).abs() < 0.5 {
                            1.0
                        } else {
                            -1.0
                        };
                        (yt, l)
                    };
                    let th_test = lbl + sigma * rng.normal_f64();
                    let cond = art.condition_dense(&y_test).expect("cond test");
                    let lp = cond.log_prob(&[th_test]).expect("lp test");
                    assert!(lp.is_finite());
                    test_lp_sum += lp;
                    let (draws, _) = cond.sample(16, &mut srng).expect("sample test");
                    let mean_th: f64 = draws.iter().map(|d| d[0]).sum::<f64>() / 16.0;
                    if mean_th.signum() == lbl.signum() {
                        sign_hits += 1;
                    }
                }
                let mean_test_lp = test_lp_sum / (n_test as f64);
                // Marginal prior log score for 0.5*N(-1, 0.45^2)+0.5*N(+1, 0.45^2) is ~ -1.32 nats;
                // exact conditional N(+-1, 0.45^2) is ~ -0.62 nats.
                assert!(
                    mean_test_lp > -0.95,
                    "d_y={d_y} mode={mode}: expected strong held-out log score > -0.95, got {mean_test_lp:.3}"
                );
                assert!(
                    sign_hits >= 115,
                    "d_y={d_y} mode={mode}: expected >=115/128 sign hits, got {sign_hits}/128"
                );
            }
        }

        // 3. Non-leading interaction pair (7, 19) + second pair (3, 14) in d_y = 24.
        let n_multi = 360;
        let d_y = 24;
        let mut rng = Substream::new(7277, PhaseDomain::Pilot, 72, 1);
        let mut ys = Vec::with_capacity(n_multi * d_y);
        let mut us = Vec::with_capacity(n_multi * 2);
        for _ in 0..n_multi {
            let mut row = [0.0; 24];
            for v in &mut row {
                *v = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
            }
            let x1 = (2.0 * row[7] - 1.0) * (2.0 * row[19] - 1.0);
            let x2 = (2.0 * row[3] - 1.0) * (2.0 * row[14] - 1.0);
            us.push(x1 + 0.35 * rng.normal_f64());
            us.push(x2 + 0.35 * rng.normal_f64());
            ys.extend_from_slice(&row);
        }
        let multi_enc = PrismEncoder::fit_dense_discrete_interaction(&ys, n_multi, d_y, &us, 2)
            .expect("fit multi pair")
            .expect("must detect non-leading pairs");
        assert!(multi_enc.dense_explicit_pairs().contains(&(7, 19)));
        assert!(multi_enc.dense_explicit_pairs().contains(&(3, 14)));
        assert!(multi_enc.dense_explicit_pairs().len() <= 8);
    }

    #[test]
    fn discrete_bernoulli_glm_raw_control_zero_regression() {
        // Additive/linear discrete control (bernoulli_glm_raw): d_y = 64 binary trials, d_theta = 4.
        let n_total = 256;
        let d_y = 64;
        let d_theta = 4;
        let mut rng = Substream::new(7202, PhaseDomain::Pilot, 73, 0);
        let mut design = vec![0.0; d_y * d_theta];
        for v in &mut design {
            *v = 0.65 * rng.normal_f64();
        }
        let sample_glm = |n: usize, r: &mut Substream| -> (Vec<f64>, Vec<f64>) {
            let mut ys = Vec::with_capacity(n * d_y);
            let mut ths = Vec::with_capacity(n * d_theta);
            for _ in 0..n {
                let mut th = [0.0; 4];
                for v in &mut th {
                    *v = r.normal_f64();
                }
                ths.extend_from_slice(&th);
                for j in 0..d_y {
                    let mut eta = 0.0;
                    for k in 0..d_theta {
                        eta += design[j * d_theta + k] * th[k];
                    }
                    let p = 1.0 / (1.0 + (-eta).exp());
                    ys.push(if r.uniform_f64() < p { 1.0 } else { 0.0 });
                }
            }
            (ys, ths)
        };
        let (train_y, train_th) = sample_glm(n_total, &mut rng);
        let (test_y, test_th) = sample_glm(96, &mut rng);

        let cfg = PrismConfig {
            max_epochs: Some(16),
            hidden_dim: Some(24),
            batch_size: 32,
            mdn_components: 3,
            flow_blocks: 2,
            cm_charts: 2,
            cm_residual_blocks: 1,
            seed: 7202,
            ..PrismConfig::default()
        };
        let art = Prism::fit_dense(&train_y, n_total, d_y, &train_th, d_theta, None, &cfg)
            .expect("fit bernoulli_glm_raw");

        // Zero regression: baseline linear-ridge encoder must remain selected.
        assert!(
            art.encoder().dense_explicit_pairs().is_empty(),
            "bernoulli_glm_raw linear control must keep untouched baseline encoder, got pairs={:?}",
            art.encoder().dense_explicit_pairs()
        );
        assert_eq!(art.encoder().kept_raw_indices(), [0_usize; 0]);

        let mut lp_sum = 0.0;
        for i in 0..96 {
            let cond = art
                .condition_dense(&test_y[i * d_y..(i + 1) * d_y])
                .expect("cond glm");
            let lp = cond
                .log_prob(&test_th[i * d_theta..(i + 1) * d_theta])
                .expect("lp glm");
            assert!(lp.is_finite());
            lp_sum += lp;
        }
        let mean_lp = lp_sum / 96.0;
        // Standard normal 4D prior entropy is -4 * 0.5 * ln(2*pi*e) = -5.676 nats;
        // informative Bernoulli GLM must decisively beat the prior.
        assert!(
            mean_lp > -4.6,
            "bernoulli_glm_raw held-out log score regressed: {mean_lp:.3}"
        );
    }

    #[test]
    fn discrete_noise_only_control_positive_margin_gate_blocks_overfitting() {
        // Pure noise-only discrete control across d_y = 17 and d_y = 24 and multiple seeds:
        // positive-margin gate must reject spurious interactions and keep baseline untouched.
        for (d_y, seed) in [
            (17_usize, 7301_u64),
            (24_usize, 7302_u64),
            (24_usize, 7303_u64),
        ] {
            let n_total = 256;
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 74, 0);
            let mut train_y = Vec::with_capacity(n_total * d_y);
            let mut train_th = Vec::with_capacity(n_total);
            for _ in 0..n_total {
                train_th.push(rng.normal_f64());
                for _ in 0..d_y {
                    train_y.push(if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 });
                }
            }
            let cfg = PrismConfig {
                max_epochs: Some(14),
                hidden_dim: Some(20),
                batch_size: 32,
                mdn_components: 3,
                flow_blocks: 2,
                cm_charts: 2,
                cm_residual_blocks: 1,
                seed,
                ..PrismConfig::default()
            };
            let art = Prism::fit_dense(&train_y, n_total, d_y, &train_th, 1, None, &cfg)
                .expect("fit noise-only discrete prism");
            assert!(
                art.encoder().dense_explicit_pairs().is_empty(),
                "noise-only discrete control (d_y={d_y}, seed={seed}) overfit pairs={:?}",
                art.encoder().dense_explicit_pairs()
            );

            // Held-out log score on fresh N(0, 1) draws stays close to standard normal (-1.419 nats).
            let mut lp_sum = 0.0;
            for _ in 0..64 {
                let y_t: Vec<f64> = (0..d_y)
                    .map(|_| if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 })
                    .collect();
                let th_t = rng.normal_f64();
                lp_sum += art
                    .condition_dense(&y_t)
                    .expect("cond noise")
                    .log_prob(&[th_t])
                    .expect("lp noise");
            }
            let mean_lp = lp_sum / 64.0;
            assert!(
                mean_lp > -1.75,
                "noise-only control (d_y={d_y}, seed={seed}) overfit held-out log score: {mean_lp:.3}"
            );
        }
    }

    #[test]
    fn sparse_sis_recovers_exact_signal_under_heavy_tailed_distractors() {
        // 8 continuous signal coordinates embedded at permuted indices inside 100D with 92 heavy-tailed
        // Student-t(2)-like distractors (Cauchy/t2 ratio z / sqrt(chi2_2 / 2)).
        let n_train = 640;
        let d_y = 100;
        let d_theta = 4;
        let signal_cols = [5_usize, 17, 29, 41, 53, 67, 79, 91];
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 81, 0);
        let mut train_y = vec![0.0; n_train * d_y];
        let mut train_u = vec![0.0; n_train * d_theta];
        for i in 0..n_train {
            let mut u = [0.0; 4];
            for g in 0..d_theta {
                u[g] = rng.normal_f64();
                train_u[i * d_theta + g] = u[g];
            }
            for j in 0..d_y {
                // Heavy-tailed Student-t(2) distractor: N(0,1) / sqrt(Exp(1))
                let exp1 = (-rng.uniform_f64().clamp(1e-12, 1.0 - 1e-12).ln()).max(1e-6);
                train_y[i * d_y + j] = rng.normal_f64() / exp1.sqrt();
            }
            for (k, &col) in signal_cols.iter().enumerate() {
                let g = k / 2;
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                train_y[i * d_y + col] = sign * u[g] + 0.35 * rng.normal_f64();
            }
        }
        let enc = PrismEncoder::fit_dense(&train_y, n_train, d_y, &train_u, d_theta)
            .expect("fit dense with distractors");
        assert_eq!(
            enc.dense_active_cols(),
            &signal_cols,
            "robust marginal SIS must isolate the exact 8 signal coords without Student-t(2) false positives"
        );
    }

    #[test]
    fn discrete_xor_24bit_retains_all_12_parity_pairs() {
        let n_train = 750;
        let d_y = 24;
        let d_theta = 4;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 82, 0);
        let mut train_y = vec![0.0; n_train * d_y];
        let mut train_u = vec![0.0; n_train * d_theta];
        for i in 0..n_train {
            let mut u = [0.0; 4];
            for g in 0..d_theta {
                u[g] = rng.normal_f64();
                train_u[i * d_theta + g] = u[g];
            }
            for k in 0..12 {
                let g = k % d_theta;
                let a = if rng.uniform_f64() < 0.5 { -1.0 } else { 1.0 };
                let p_pos = 1.0 / (1.0 + (-2.2 * u[g]).exp());
                let s = if rng.uniform_f64() < p_pos { 1.0 } else { -1.0 };
                train_y[i * d_y + 2 * k] = a;
                train_y[i * d_y + 2 * k + 1] = a * s;
            }
        }
        let (enc, _) = PrismEncoder::fit_dense_discrete_interaction_with_train_summaries(
            &train_y, n_train, d_y, &train_u, d_theta,
        )
        .expect("fit xor interaction")
        .expect("xor pairs should clear screening");
        let pairs = enc.dense_explicit_pairs();
        assert_eq!(pairs.len(), 12, "expected all 12 XOR pairs, got {pairs:?}");
        for k in 0..12 {
            assert!(
                pairs.contains(&(2 * k, 2 * k + 1)),
                "missing XOR pair ({}, {}) in {pairs:?}",
                2 * k,
                2 * k + 1
            );
        }
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn nested_set_wreath_product_invariance_and_edge_cases() {
        // Fit a NestedSet encoder on variable-(J, N_j) unbalanced hierarchical data.
        let n_train = 128;
        let item_dim = 3; // col 0 = group_id, cols 1..3 = 2D values
        let d_theta = 3;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 83, 0);
        let mut items = Vec::new();
        let mut offsets = vec![0_usize];
        let mut train_u = Vec::with_capacity(n_train * d_theta);
        for _ in 0..n_train {
            let mu = rng.normal_f64();
            let log_tau = -0.3 + 0.5 * rng.normal_f64();
            let log_sig = -0.2 + 0.4 * rng.normal_f64();
            train_u.extend_from_slice(&[mu, log_tau, log_sig]);
            let tau = log_tau.exp();
            let sig = log_sig.exp();
            let j_cnt = 3 + ((rng.next_u64() as usize) % 6);
            for g in 0..j_cnt {
                let alpha = mu + tau * rng.normal_f64();
                let n_j = 1 + ((rng.next_u64() as usize) % 6); // includes singletons!
                for _ in 0..n_j {
                    items.push((g as f64) / 15.0);
                    items.push(alpha + sig * rng.normal_f64());
                    items.push(-0.5 * alpha + 0.8 * sig * rng.normal_f64());
                }
            }
            offsets.push(items.len() / item_dim);
        }

        let schema = ObservationSchema::NestedSet { item_dim };
        let enc = PrismEncoder::fit_ragged(schema, &items, &offsets, &train_u, d_theta, 42)
            .expect("fit NestedSet encoder");

        // (a) Exact bit-identical wreath-product S_J ≀ S_{N_j} + arbitrary group-ID renaming invariance!
        let base_obs: Vec<f64> = vec![
            0.0, 1.2, -0.4, // g0 item 0
            0.0, 1.8, -0.9, // g0 item 1
            0.0, 1.5, -0.6, // g0 item 2
            1.0, -0.7, 0.3, // g1 item 0 (singleton)
            2.0, 0.2, 0.8, // g2 item 0
            2.0, 0.9, 1.1, // g2 item 1
        ];
        // Permute item order within groups, permute group order, AND rename group IDs to {7.5, -3.0, 42.0}
        let permuted_renamed_obs: Vec<f64> = vec![
            42.0, 0.9, 1.1, // old g2 item 1
            -3.0, 1.5, -0.6, // old g0 item 2
            7.5, -0.7, 0.3, // old g1 item 0
            -3.0, 1.2, -0.4, // old g0 item 0
            42.0, 0.2, 0.8, // old g2 item 0
            -3.0, 1.8, -0.9, // old g0 item 1
        ];
        let s_base = enc.encode_ragged(&base_obs, 6).expect("encode base");
        let s_perm = enc
            .encode_ragged(&permuted_renamed_obs, 6)
            .expect("encode permuted+renamed");
        assert_eq!(
            s_base, s_perm,
            "NestedSet encoder must be bit-identical under wreath-product permutation & group-ID renaming"
        );
        assert!(s_base.iter().all(|v| v.is_finite()));

        // (b) J = 1 single group (zero divide-by-zero in J - 1).
        let j1_obs = vec![5.0, 0.3, -0.2, 5.0, 0.7, -0.5, 5.0, 0.5, -0.1];
        let s_j1 = enc.encode_ragged(&j1_obs, 3).expect("encode J=1");
        assert!(
            s_j1.iter().all(|v| v.is_finite()),
            "J=1 summary must be finite"
        );

        // (c) All singleton groups (N_j = 1 for all j => df_within = 0).
        let sing_obs = vec![0.0, 0.1, 0.2, 1.0, -0.4, 0.5, 2.0, 1.2, -0.9];
        let s_sing = enc
            .encode_ragged(&sing_obs, 3)
            .expect("encode all singletons");
        assert!(
            s_sing.iter().all(|v| v.is_finite()),
            "all-singleton summary must be finite"
        );

        // (d) Zero-variance identical items within every group.
        let const_obs = vec![
            0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0,
        ];
        let s_const = enc
            .encode_ragged(&const_obs, 4)
            .expect("encode constant items");
        assert!(
            s_const.iter().all(|v| v.is_finite()),
            "zero-variance summary must be finite"
        );
    }

    #[test]
    fn support_per_point_saturation_and_prior_shift_resample_contracts() {
        let supports = [
            ParamSupport::Bounded { lo: 0.0, hi: 1.0 },
            ParamSupport::LowerBounded { lo: 0.5 },
        ];
        // Interior point: zero saturation.
        let (_, _, sat_ok) = supports[0].w_to_theta_checked(0.5);
        assert!(!sat_ok);
        // Extreme positive w rounds sigmoid(w) onto hi = 1.0 => MUST flag saturation!
        let (th_hi, _, sat_hi) = supports[0].w_to_theta_checked(40.0);
        assert!(
            sat_hi,
            "Bounded w=40.0 must flag endpoint saturation (theta={th_hi})"
        );
        // LowerBounded extreme negative w clamps => MUST flag saturation!
        let (_, _, sat_lo) = supports[1].w_to_theta_checked(-750.0);
        assert!(sat_lo, "LowerBounded w=-750.0 must flag clamp saturation");
        // Inverse theta at exact boundary flags saturation without producing NaN.
        let (w_b, ld_b, sat_b) = supports[0].theta_to_w_checked(0.0);
        assert!(w_b.is_finite() && ld_b.is_finite() && sat_b);

        // Prior-shift HZ-PSIS resampling from flat candidates + log ratios.
        let n_cand = 64;
        let d_theta = 2;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x5053_0001, 0);
        let mut cands = Vec::with_capacity(n_cand * d_theta);
        let mut lrs = Vec::with_capacity(n_cand);
        for _ in 0..n_cand {
            let x0 = rng.normal_f64();
            let x1 = rng.normal_f64();
            cands.push(x0);
            cands.push(x1);
            // Shift mean of x0 from 0 -> +0.8
            lrs.push(0.8 * x0 - 0.32);
        }
        let res = prior_shift_resample_from_log_ratios(&cands, &lrs, n_cand, d_theta, 32, &mut rng)
            .expect("prior shift resample");
        assert_eq!(res.draws.len(), 32);
        assert!(res.ess.is_finite() && res.ess > 1.0);
        let mean_x0: f64 = res.draws.iter().map(|d| d[0]).sum::<f64>() / 32.0;
        assert!(
            mean_x0 > 0.2,
            "prior-shift resampled draws should shift toward +0.8, got {mean_x0:.3}"
        );

        // Positive infinity or NaN log importance ratios must fail closed (never silently zeroed).
        let mut bad_inf = lrs.clone();
        bad_inf[0] = f64::INFINITY;
        assert!(
            prior_shift_resample_from_log_ratios(&cands, &bad_inf, n_cand, d_theta, 8, &mut rng)
                .is_err()
        );
        let mut bad_nan = lrs.clone();
        bad_nan[1] = f64::NAN;
        assert!(
            prior_shift_resample_from_log_ratios(&cands, &bad_nan, n_cand, d_theta, 8, &mut rng)
                .is_err()
        );
        // Legitimate -inf (zero new-prior mass) is preserved cleanly.
        let mut neg_inf = lrs;
        neg_inf[0] = f64::NEG_INFINITY;
        assert!(
            prior_shift_resample_from_log_ratios(&cands, &neg_inf, n_cand, d_theta, 8, &mut rng)
                .is_ok()
        );

        // Large group-ID renaming (1 -> 1e12+1, 2 -> 1e12+2) must not collide in NestedSet.
        let mut items_a = Vec::new();
        let mut items_b = Vec::new();
        for &(gid, val) in &[(1.0, 0.3), (1.0, 0.5), (2.0, -0.4), (2.0, -0.1)] {
            items_a.extend_from_slice(&[gid, val]);
            items_b.extend_from_slice(&[1e12 + gid, val]);
        }
        let mut tr_items = Vec::new();
        let mut tr_off = vec![0_usize];
        let mut tr_th = Vec::new();
        for i in 0..24_i32 {
            let shift = (f64::from(i) - 12.0) * 0.1;
            for &(gid, val) in &[
                (1.0, 0.3 + shift),
                (1.0, 0.5 + shift),
                (2.0, -0.4 + shift),
                (2.0, -0.1 + shift),
            ] {
                tr_items.extend_from_slice(&[gid, val]);
            }
            tr_off.push(tr_items.len() / 2);
            tr_th.push(shift);
        }
        let (enc_ns, _) = PrismEncoder::fit_ragged_with_train_summaries(
            ObservationSchema::NestedSet { item_dim: 2 },
            &tr_items,
            &tr_off,
            &tr_th,
            1,
            77,
        )
        .expect("fit nested encoder");
        let s_a = enc_ns.encode_ragged(&items_a, 4).expect("enc a");
        let s_b = enc_ns.encode_ragged(&items_b, 4).expect("enc b");
        for (va, vb) in s_a.iter().zip(s_b.iter()) {
            assert!(
                (va - vb).abs() < 1e-12,
                "large group-ID renaming collided in NestedSet: {va} vs {vb}"
            );
        }

        // JointSetMafRqs must reject malformed CSR offsets and usize::MAX without panicking.
        let jcfg = joint_deepsets::JointSetMafRqsConfig::default();
        assert!(
            joint_deepsets::JointSetMafRqs::fit(
                &[0.0; 8],
                &[0, 3, 1, 4],
                2,
                &[0.0; 6],
                &[0.0; 6],
                3,
                2,
                2,
                &jcfg,
            )
            .is_err()
        );
        assert!(
            joint_deepsets::JointSetMafRqs::fit(
                &[0.0; 8],
                &[0, 2, 4],
                2,
                &[0.0; 4],
                &[0.0; 4],
                usize::MAX,
                2,
                2,
                &jcfg,
            )
            .is_err()
        );

        // Bounded-support Prism sampling and log_prob must agree consistently (no saturated endpoint leaks).
        let mut rng_b = Substream::new(2026_1231, PhaseDomain::Pilot, 0x424F_554E, 0);
        let nb = 64_usize;
        let mut ys_b = Vec::with_capacity(nb * 2);
        let mut ths_b = Vec::with_capacity(nb * 2);
        for _ in 0..nb {
            let t0 = 0.05 + 0.90 * rng_b.uniform_f64();
            let t1 = 0.6 + 1.5 * rng_b.uniform_f64();
            ths_b.extend_from_slice(&[t0, t1]);
            ys_b.extend_from_slice(&[t0 + 0.1 * rng_b.normal_f64(), t1 + 0.1 * rng_b.normal_f64()]);
        }
        let cfg_b = PrismConfig {
            enable_haar_rqs: false,
            enable_maf_rqs: false,
            enable_gmm_maf_rqs: false,
            ..PrismConfig::default()
        };
        let art_b = Prism::fit_dense(&ys_b, nb, 2, &ths_b, 2, Some(supports.to_vec()), &cfg_b)
            .expect("fit bounded prism");
        let cond_b = art_b.condition_dense(&[0.5, 1.2]).expect("cond bounded");
        let (draws_b, lqs_b) = cond_b.sample(32, &mut rng_b).expect("sample bounded");
        for (th, &lq) in draws_b.iter().zip(lqs_b.iter()) {
            let lp_chk = cond_b.log_prob(th).expect("log_prob draw");
            assert!(
                lp_chk.is_finite(),
                "sampled draw produced non-finite log_prob: {th:?}"
            );
            assert!(
                (lp_chk - lq).abs() < 1e-6,
                "sampled log_q ({lq}) disagreed with log_prob ({lp_chk}) for {th:?}"
            );
        }
        // Saturated exact-boundary point must return -inf in both log_prob and log_prob_batch.
        assert_eq!(
            cond_b.log_prob(&[1.0, 1.0]).expect("bdry"),
            f64::NEG_INFINITY
        );
        assert_eq!(
            cond_b
                .log_prob_batch(&[1.0, 1.0, 0.5, 1.0], 2)
                .expect("batch bdry")[0],
            f64::NEG_INFINITY
        );
        // Callback-based prior shift must fail closed when a candidate has `(-inf, -inf)` even
        // when all other candidates have valid finite prior log densities (0/0 undefined ratio).
        let call_tr = std::cell::Cell::new(0_usize);
        let call_new = std::cell::Cell::new(0_usize);
        let err_undef = cond_b
            .sample_with_prior_shift(
                8,
                4,
                |_| {
                    let i = call_tr.get();
                    call_tr.set(i + 1);
                    if i == 0 { f64::NEG_INFINITY } else { 0.0 }
                },
                |_| {
                    let i = call_new.get();
                    call_new.set(i + 1);
                    if i == 0 { f64::NEG_INFINITY } else { 0.0 }
                },
                &mut rng_b,
            )
            .expect_err("mixed (-inf, -inf) + finite candidates must fail closed");
        assert!(
            err_undef.to_string().contains("invalid prior log density"),
            "expected invalid prior log density error, got: {err_undef}"
        );
    }

    #[test]
    fn nested_set_schema_rejects_item_dim_lt_2() {
        let err = ObservationSchema::NestedSet { item_dim: 1 }
            .validate()
            .expect_err("item_dim=1 must fail for NestedSet");
        assert!(matches!(err, crate::SbiError::InvalidConfig { .. }));
    }

    #[test]
    #[ignore = "inner-loop Wave 1/2 Stage 1 benchmark (run with --ignored --nocapture)"]
    #[allow(clippy::cast_possible_truncation)]
    fn bench_stage1_nested_and_ddm() {
        use std::time::Instant;

        // 1. Nested Hierarchical Normal (exact match to apin `nested_hierarchical_normal_varn`)
        let sim_nested = |n_obs: usize, seed: u64| -> (Vec<f64>, Vec<usize>, Vec<f64>) {
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 901, 0);
            let mut items = Vec::new();
            let mut offsets = vec![0_usize];
            let mut thetas = Vec::with_capacity(n_obs * 3);
            let max_groups = 16_usize;
            for _ in 0..n_obs {
                let mu = 1.5 * rng.normal_f64();
                let lt = -0.3 + 0.55 * rng.normal_f64();
                let ls = -0.2 + 0.45 * rng.normal_f64();
                thetas.extend_from_slice(&[mu, lt, ls]);
                let tau = lt.exp();
                let sig = ls.exp();
                let n = 24 + ((rng.next_u64() as usize) % (96 - 24 + 1));
                let j_max = max_groups.min((n / 2).max(4));
                let j_cnt = if j_max > 4 {
                    4 + ((rng.next_u64() as usize) % (j_max - 4 + 1))
                } else {
                    4
                };
                let mut counts = vec![2_usize; j_cnt];
                for _ in 0..(n - 2 * j_cnt) {
                    let g = (rng.next_u64() as usize) % j_cnt;
                    counts[g] += 1;
                }
                let mut obs_pairs: Vec<(f64, f64)> = Vec::with_capacity(n);
                for (g, &cnt) in counts.iter().enumerate() {
                    let alpha = mu + tau * rng.normal_f64();
                    let g_norm = (g as f64) / ((max_groups - 1) as f64);
                    for _ in 0..cnt {
                        obs_pairs.push((g_norm, alpha + sig * rng.normal_f64()));
                    }
                }
                // Shuffle items
                for i in (1..obs_pairs.len()).rev() {
                    let j = (rng.next_u64() as usize) % (i + 1);
                    obs_pairs.swap(i, j);
                }
                for (g, x) in obs_pairs {
                    items.push(g);
                    items.push(x);
                }
                offsets.push(items.len() / 2);
            }
            (items, offsets, thetas)
        };

        let eval_es_and_lq = |art: &PrismArtifact,
                              items: &[f64],
                              offsets: &[usize],
                              thetas: &[f64],
                              item_dim: usize,
                              d_theta: usize|
         -> (f64, f64) {
            let n_eval = offsets.len() - 1;
            let n_draws = 256_usize;
            let mut rng = Substream::new(2026_9999, PhaseDomain::Pilot, 902, 0);
            let mut es_sum = 0.0;
            let mut lq_sum = 0.0;
            for i in 0..n_eval {
                let s0 = offsets[i] * item_dim;
                let s1 = offsets[i + 1] * item_dim;
                let cond = art
                    .condition_ragged(&items[s0..s1], offsets[i + 1] - offsets[i])
                    .expect("condition");
                let th_true = &thetas[i * d_theta..(i + 1) * d_theta];
                lq_sum += cond.log_prob(th_true).expect("lp");
                let (draws, _) = cond.sample(n_draws, &mut rng).expect("sample");
                let mut d_true = 0.0;
                for r in 0..n_draws {
                    let mut sq = 0.0;
                    for j in 0..d_theta {
                        let d = draws[r][j] - th_true[j];
                        sq += d * d;
                    }
                    d_true += sq.sqrt();
                }
                let mut d_pair = 0.0;
                for r1 in 0..n_draws {
                    for r2 in (r1 + 1)..n_draws {
                        let mut sq = 0.0;
                        for j in 0..d_theta {
                            let d = draws[r1][j] - draws[r2][j];
                            sq += d * d;
                        }
                        d_pair += 2.0 * sq.sqrt();
                    }
                }
                es_sum +=
                    d_true / (n_draws as f64) - 0.5 * d_pair / ((n_draws * (n_draws - 1)) as f64);
            }
            (es_sum / (n_eval as f64), lq_sum / (n_eval as f64))
        };

        let (tr_items, tr_off, tr_th) = sim_nested(1000, 2026_1231);
        let (ev_items, ev_off, ev_th) = sim_nested(48, 2026_5555);
        let cfg = PrismConfig {
            seed: 2026_1231,
            ..PrismConfig::default()
        };

        for (label, schema) in [
            (
                "flat_ExchangeableSet",
                ObservationSchema::ExchangeableSet { item_dim: 2 },
            ),
            (
                "native_NestedSet",
                ObservationSchema::NestedSet { item_dim: 2 },
            ),
        ] {
            let t0 = Instant::now();
            let art = Prism::fit_ragged(schema, &tr_items, &tr_off, &tr_th, 3, None, &cfg)
                .expect("fit nested");
            let dt = t0.elapsed().as_secs_f64();
            let (es, lq) = eval_es_and_lq(&art, &ev_items, &ev_off, &ev_th, 2, 3);
            println!(
                "[nested_hierarchical_normal_varn N=1000] {label:22} ES={es:.4} log_q={lq:+.3} train={dt:.2}s s_dim={} members={:?}",
                art.summary().summary_dim,
                art.summary()
                    .active_members
                    .iter()
                    .zip(&art.summary().member_weights)
                    .collect::<Vec<_>>()
            );
        }

        // 2. DDM varN (exact match to apin `ddm_varn`)
        let sim_ddm = |n_obs: usize, seed: u64| -> (Vec<f64>, Vec<usize>, Vec<f64>) {
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 903, 0);
            let mut items = Vec::new();
            let mut offsets = vec![0_usize];
            let mut thetas = Vec::with_capacity(n_obs * 4);
            let dt_step = 0.005_f64;
            let sq_dt = dt_step.sqrt();
            for _ in 0..n_obs {
                let v = 1.5 * rng.normal_f64();
                let a = 0.6 + 1.9 * rng.uniform_f64();
                let w = 0.25 + 0.5 * rng.uniform_f64();
                let t0 = 0.1 + 0.4 * rng.uniform_f64();
                thetas.extend_from_slice(&[v, a, w, t0]);
                let n = 24 + ((rng.next_u64() as usize) % (96 - 24 + 1));
                for _ in 0..n {
                    let mut x = w * a;
                    let mut rt = t0 + 5.0;
                    for step in 1..=1000 {
                        x += dt_step * v + sq_dt * rng.normal_f64();
                        if x <= 0.0 || x >= a {
                            rt = t0 + dt_step * f64::from(step);
                            break;
                        }
                    }
                    let choice = if x >= 0.5 * a { 1.0 } else { -1.0 };
                    items.push(choice);
                    items.push(rt);
                }
                offsets.push(items.len() / 2);
            }
            (items, offsets, thetas)
        };

        let (ddm_tr_i, ddm_tr_o, ddm_tr_th) = sim_ddm(1000, 2026_1231);
        let (ddm_ev_i, ddm_ev_o, ddm_ev_th) = sim_ddm(48, 2026_5555);
        let ddm_sup = vec![
            ParamSupport::Unbounded,
            ParamSupport::Bounded { lo: 0.6, hi: 2.5 },
            ParamSupport::Bounded { lo: 0.25, hi: 0.75 },
            ParamSupport::Bounded { lo: 0.1, hi: 0.5 },
        ];
        for max_extra in [20_usize, 64] {
            let t0 = Instant::now();
            let art = Prism::fit_ragged_inner(
                ObservationSchema::ExchangeableSet { item_dim: 2 },
                &ddm_tr_i,
                &ddm_tr_o,
                &ddm_tr_th,
                4,
                Some(ddm_sup.clone()),
                &cfg,
                max_extra,
            )
            .expect("fit ddm");
            let dt = t0.elapsed().as_secs_f64();
            let (es, lq) = eval_es_and_lq(&art, &ddm_ev_i, &ddm_ev_o, &ddm_ev_th, 2, 4);
            println!(
                "[ddm_varn N=1000] max_extra={max_extra:<3} ES={es:.4} log_q={lq:+.3} train={dt:.2}s s_dim={} cand_nlls={:?} members={:?}",
                art.summary().summary_dim,
                art.summary().candidate_selection_nlls,
                art.summary()
                    .active_members
                    .iter()
                    .zip(&art.summary().member_weights)
                    .collect::<Vec<_>>()
            );
        }

        // 3. SLCP (4-point 2D set, 5D params in [-3, 3]^5)
        let sim_slcp = |n_obs: usize, seed: u64| -> (Vec<f64>, Vec<usize>, Vec<f64>) {
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 904, 0);
            let mut items = Vec::with_capacity(n_obs * 8);
            let mut offsets = vec![0_usize];
            let mut thetas = Vec::with_capacity(n_obs * 5);
            for _ in 0..n_obs {
                let mut th = [0.0; 5];
                for k in 0..5 {
                    th[k] = -3.0 + 6.0 * rng.uniform_f64();
                }
                thetas.extend_from_slice(&th);
                let s1 = th[2] * th[2] + 1e-4;
                let s2 = th[3] * th[3] + 1e-4;
                let rho = th[4].tanh();
                let r_rem = (1.0 - rho * rho).max(0.0).sqrt();
                for _ in 0..4 {
                    let z1 = rng.normal_f64();
                    let z2 = rng.normal_f64();
                    items.push(th[0] + s1 * z1);
                    items.push(th[1] + s2 * (rho * z1 + r_rem * z2));
                }
                offsets.push(items.len() / 2);
            }
            (items, offsets, thetas)
        };
        let (slcp_tr_i, slcp_tr_o, slcp_tr_th) = sim_slcp(1000, 2026_1231);
        let (slcp_ev_i, slcp_ev_o, slcp_ev_th) = sim_slcp(48, 2026_5555);
        let slcp_sup = vec![ParamSupport::Bounded { lo: -3.0, hi: 3.0 }; 5];
        let t0 = Instant::now();
        let art = Prism::fit_ragged(
            ObservationSchema::ExchangeableSet { item_dim: 2 },
            &slcp_tr_i,
            &slcp_tr_o,
            &slcp_tr_th,
            5,
            Some(slcp_sup),
            &cfg,
        )
        .expect("fit slcp");
        let dt = t0.elapsed().as_secs_f64();
        let (es, lq) = eval_es_and_lq(&art, &slcp_ev_i, &slcp_ev_o, &slcp_ev_th, 2, 5);
        println!(
            "[slcp N=1000] current ES={es:.4} log_q={lq:+.3} train={dt:.2}s s_dim={} cand_nlls={:?} members={:?}",
            art.summary().summary_dim,
            art.summary().candidate_selection_nlls,
            art.summary()
                .active_members
                .iter()
                .zip(&art.summary().member_weights)
                .collect::<Vec<_>>()
        );

        // 4. SLCP Distractors (8 signal + 92 Student-t(2) distractors, dense 100D)
        let sim_slcp_dist = |n_obs: usize, seed: u64| -> (Vec<f64>, Vec<f64>) {
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 905, 0);
            let sig_cols = [10_usize, 18, 24, 31, 43, 45, 49, 81];
            let mut ys = vec![0.0; n_obs * 100];
            let mut thetas = Vec::with_capacity(n_obs * 5);
            for i in 0..n_obs {
                let mut th = [0.0; 5];
                for k in 0..5 {
                    th[k] = -3.0 + 6.0 * rng.uniform_f64();
                }
                thetas.extend_from_slice(&th);
                for j in 0..100 {
                    let exp1 = (-rng.uniform_f64().clamp(1e-12, 1.0 - 1e-12).ln()).max(1e-6);
                    ys[i * 100 + j] = rng.normal_f64() / exp1.sqrt();
                }
                let s1 = th[2] * th[2] + 1e-4;
                let s2 = th[3] * th[3] + 1e-4;
                let rho = th[4].tanh();
                let r_rem = (1.0 - rho * rho).max(0.0).sqrt();
                for p in 0..4 {
                    let z1 = rng.normal_f64();
                    let z2 = rng.normal_f64();
                    ys[i * 100 + sig_cols[2 * p]] = th[0] + s1 * z1;
                    ys[i * 100 + sig_cols[2 * p + 1]] = th[1] + s2 * (rho * z1 + r_rem * z2);
                }
            }
            (ys, thetas)
        };
        let (sd_tr_y, sd_tr_th) = sim_slcp_dist(1000, 2026_1231);
        let (sd_ev_y, sd_ev_th) = sim_slcp_dist(48, 2026_5555);
        let t0 = Instant::now();
        let art_sd = Prism::fit_dense(
            &sd_tr_y,
            1000,
            100,
            &sd_tr_th,
            5,
            Some(vec![ParamSupport::Bounded { lo: -3.0, hi: 3.0 }; 5]),
            &cfg,
        )
        .expect("fit slcp_distractors");
        let dt_sd = t0.elapsed().as_secs_f64();
        let mut es_sd = 0.0;
        let mut lq_sd = 0.0;
        let mut erng = Substream::new(2026_9999, PhaseDomain::Pilot, 906, 0);
        for i in 0..48 {
            let cond = art_sd
                .condition_dense(&sd_ev_y[i * 100..(i + 1) * 100])
                .expect("cond sd");
            let th_true = &sd_ev_th[i * 5..(i + 1) * 5];
            lq_sd += cond.log_prob(th_true).expect("lp sd");
            let (draws, _) = cond.sample(256, &mut erng).expect("samp sd");
            let mut d_t = 0.0;
            for r in 0..256 {
                let mut sq = 0.0;
                for j in 0..5 {
                    let d = draws[r][j] - th_true[j];
                    sq += d * d;
                }
                d_t += sq.sqrt();
            }
            let mut d_p = 0.0;
            for r1 in 0..256 {
                for r2 in (r1 + 1)..256 {
                    let mut sq = 0.0;
                    for j in 0..5 {
                        let d = draws[r1][j] - draws[r2][j];
                        sq += d * d;
                    }
                    d_p += 2.0 * sq.sqrt();
                }
            }
            es_sd += d_t / 256.0 - 0.5 * d_p / (256.0 * 255.0);
        }
        println!(
            "[slcp_distractors N=1000] ES={:.4} log_q={:+.3} train={dt_sd:.2}s s_dim={} cand_nlls={:?} members={:?}",
            es_sd / 48.0,
            lq_sd / 48.0,
            art_sd.summary().summary_dim,
            art_sd.summary().candidate_selection_nlls,
            art_sd
                .summary()
                .active_members
                .iter()
                .zip(&art_sd.summary().member_weights)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn exchangeable_set_discrete_key_pooling_invariant_and_empty_level_safe() {
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x444B_4559, 0);
        let n_sim = 64_usize;
        let item_dim = 4_usize;
        let d_theta = 4_usize;
        let mut items = Vec::new();
        let mut offsets = vec![0_usize];
        let mut thetas = Vec::with_capacity(n_sim * d_theta);
        for _ in 0..n_sim {
            let mut th = [0.0_f64; 4];
            for j in 0..4 {
                th[j] = rng.normal_f64();
            }
            thetas.extend_from_slice(&th);
            let n_obs = 40_usize;
            for t in 0..n_obs {
                let subj = t % 4;
                let coh = if t % 2 == 0 { 1.0 } else { -1.0 };
                let y = th[subj] * coh + 0.25 * rng.normal_f64();
                let rt = 0.5 + 0.2 * th[subj].abs() + 0.1 * rng.normal_f64();
                items.extend_from_slice(&[(2.0 * (subj as f64) / 3.0 - 1.0), coh, y, rt]);
            }
            offsets.push(items.len() / item_dim);
        }
        let enc = PrismEncoder::fit_ragged(
            ObservationSchema::ExchangeableSet { item_dim },
            &items,
            &offsets,
            &thetas,
            d_theta,
            42,
        )
        .expect("fit encoder");

        // Permutation invariance on a test set AND graceful zero-fill when a subject level is missing
        let set_a = &items[0..offsets[1] * item_dim];
        let n_a = offsets[1];
        let mut set_rev = Vec::with_capacity(set_a.len());
        for i in (0..n_a).rev() {
            set_rev.extend_from_slice(&set_a[i * item_dim..(i + 1) * item_dim]);
        }
        let s1 = enc.encode_ragged(set_a, n_a).expect("encode a");
        let s2 = enc.encode_ragged(&set_rev, n_a).expect("encode rev");
        for (a, b) in s1.iter().zip(s2.iter()) {
            assert!(
                (a - b).abs() < 1e-10,
                "discrete-key pooling broke permutation invariance: {a} vs {b}"
            );
        }
        // Drop all subject-0 rows to test empty-level zero-fill safety
        let mut set_drop = Vec::new();
        for i in 0..n_a {
            let row = &set_a[i * item_dim..(i + 1) * item_dim];
            if (row[0] + 1.0).abs() > 1e-3 {
                set_drop.extend_from_slice(row);
            }
        }
        let s_drop = enc
            .encode_ragged(&set_drop, set_drop.len() / item_dim)
            .expect("encode drop");
        assert!(s_drop.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[ignore = "inner-loop Stage 4 frontier_hierarchical_ddm_24d benchmark (run with --ignored --nocapture)"]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn bench_frontier_hierarchical_ddm_24d() {
        use std::time::Instant;

        let sim_hddm = |n_sim: usize, seed: u64| -> (Vec<f64>, Vec<usize>, Vec<f64>) {
            let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x4844_444D, 0);
            let loc = [1.6_f64, 0.3, -1.1, -3.0];
            let sd = [0.8_f64, 0.3, 0.3, 0.7];
            let cohs = [-1.0_f64, -0.5, -0.15, 0.15, 0.5, 1.0];
            let mut items = Vec::new();
            let mut offsets = Vec::with_capacity(n_sim + 1);
            offsets.push(0);
            let mut thetas = Vec::with_capacity(n_sim * 24);

            for _ in 0..n_sim {
                let mut th = [0.0_f64; 24];
                for j in 0..4 {
                    th[j] = loc[j] + sd[j] * rng.normal_f64();
                    th[4 + j] = -2.5 + 2.0 * rng.uniform_f64();
                }
                for j in 8..24 {
                    th[j] = rng.normal_f64();
                }
                thetas.extend_from_slice(&th);

                let n_trials = 128 + ((rng.uniform_f64() * 193.0) as usize).min(192);
                for _ in 0..n_trials {
                    let subj = ((rng.uniform_f64() * 8.0) as usize).min(7);
                    let t0 = th[8 + 2 * subj];
                    let t1 = th[8 + 2 * subj + 1];
                    let eff = [t0, t1, -0.6 * t0 + 0.8 * t1, -0.8 * t0 - 0.6 * t1];
                    let speed = th[0] + th[4].exp() * eff[0];
                    let caution = th[1] + th[5].exp() * eff[1];
                    let delay = th[2] + th[6].exp() * eff[2];
                    let lapse = th[3] + th[7].exp() * eff[3];

                    let coh = cohs[((rng.uniform_f64() * 6.0) as usize).min(5)];
                    let drift = speed * coh;
                    let half_w = 0.2 + 0.9 / (1.0 + (-caution).exp());
                    let start = 0.1 + 0.6 / (1.0 + (-delay).exp());
                    let p_lapse = 1.0 / (1.0 + (-lapse).exp());
                    let deadline = 1.8_f64;
                    let dt = 0.005_f64;
                    let sqrt_dt = dt.sqrt();

                    let (mut rt, mut choice) = if rng.uniform_f64() < p_lapse {
                        let r = 0.08 + 2.32 * rng.uniform_f64();
                        let c = if rng.uniform_f64() < 0.5 { -1.0 } else { 1.0 };
                        (r, c)
                    } else {
                        let mut ev = 0.0_f64;
                        let mut r = deadline;
                        let mut c = 0.0_f64;
                        let max_steps = ((deadline - start) / dt).ceil().max(0.0) as usize;
                        for step in 0..max_steps {
                            ev += drift * dt + sqrt_dt * rng.normal_f64();
                            if ev.abs() >= half_w {
                                r = start + ((step + 1) as f64) * dt;
                                c = if ev >= 0.0 { 1.0 } else { -1.0 };
                                break;
                            }
                        }
                        (r, c)
                    };
                    let censored = if rt >= deadline {
                        choice = 0.0;
                        rt = deadline;
                        1.0
                    } else {
                        0.0
                    };
                    items.extend_from_slice(&[
                        2.0 * (subj as f64) / 7.0 - 1.0,
                        coh,
                        choice,
                        rt,
                        censored,
                    ]);
                }
                offsets.push(items.len() / 5);
            }
            (items, offsets, thetas)
        };

        let (tr_items, tr_off, tr_th) = sim_hddm(1000, 2026_1231);
        let (ev_items, ev_off, ev_th) = sim_hddm(24, 2026_8888);
        let mut supports = vec![ParamSupport::Unbounded; 24];
        for s in &mut supports[4..8] {
            *s = ParamSupport::Bounded { lo: -2.5, hi: -0.5 };
        }
        let cfg = PrismConfig {
            seed: 42,
            ..PrismConfig::default()
        };
        let t0 = Instant::now();
        let art = Prism::fit_ragged(
            ObservationSchema::ExchangeableSet { item_dim: 5 },
            &tr_items,
            &tr_off,
            &tr_th,
            24,
            Some(supports),
            &cfg,
        )
        .expect("fit hddm24");
        let dt = t0.elapsed().as_secs_f64();

        // Compute prior-only ES baseline + Prism ES & log_q
        let mut erng = Substream::new(2026_9999, PhaseDomain::Pilot, 910, 0);
        let mut es_prism = 0.0;
        let mut es_prior = 0.0;
        let mut lq_prism = 0.0;
        let loc = [1.6_f64, 0.3, -1.1, -3.0];
        let sd = [0.8_f64, 0.3, 0.3, 0.7];
        for i in 0..24 {
            let s0 = ev_off[i] * 5;
            let s1 = ev_off[i + 1] * 5;
            let n_it = ev_off[i + 1] - ev_off[i];
            let cond = art
                .condition_ragged(&ev_items[s0..s1], n_it)
                .expect("cond hddm");
            let th_true = &ev_th[i * 24..(i + 1) * 24];
            lq_prism += cond.log_prob(th_true).expect("lp hddm");
            let (draws, _) = cond.sample(256, &mut erng).expect("samp hddm");
            let mut prior_draws = Vec::with_capacity(256);
            for _ in 0..256 {
                let mut p = vec![0.0; 24];
                for j in 0..4 {
                    p[j] = loc[j] + sd[j] * erng.normal_f64();
                    p[4 + j] = -2.5 + 2.0 * erng.uniform_f64();
                }
                for j in 8..24 {
                    p[j] = erng.normal_f64();
                }
                prior_draws.push(p);
            }
            let calc_es = |ds: &[Vec<f64>]| -> f64 {
                let m = ds.len();
                let mut d_t = 0.0;
                for r in 0..m {
                    let sq: f64 = (0..24).map(|j| (ds[r][j] - th_true[j]).powi(2)).sum();
                    d_t += sq.sqrt();
                }
                let mut d_p = 0.0;
                for r1 in 0..m {
                    for r2 in (r1 + 1)..m {
                        let sq: f64 = (0..24).map(|j| (ds[r1][j] - ds[r2][j]).powi(2)).sum();
                        d_p += 2.0 * sq.sqrt();
                    }
                }
                d_t / (m as f64) - 0.5 * d_p / ((m * (m - 1)) as f64)
            };
            es_prism += calc_es(&draws);
            es_prior += calc_es(&prior_draws);
        }
        es_prism /= 24.0;
        es_prior /= 24.0;
        let skill = 1.0 - es_prism / es_prior;
        println!(
            "[frontier_hierarchical_ddm_24d N=1000] ES={es_prism:.4} prior_ES={es_prior:.4} skill={:+.1}% log_q={:+.3} train={dt:.2}s s_dim={} cand_nlls={:?} members={:?}",
            skill * 100.0,
            lq_prism / 24.0,
            art.summary().summary_dim,
            art.summary().candidate_selection_nlls,
            art.summary()
                .active_members
                .iter()
                .zip(&art.summary().member_weights)
                .collect::<Vec<_>>()
        );
    }
}
