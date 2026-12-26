//! Win #20 (10WH) permanent parity, adversarial bad-conditions, and benchmark test suite
//! for `Par::Seq` BLAS-3 kernels across `genbayes`, `polished_inla`, `compiler_reparam`,
//! `fep_graph`, and `cascade_opt`.

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::needless_range_loop
)]

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use faer::Mat;
use numenomics_algo::cascade_opt::{CascadeOptConfig, FnGradOracle, FnOracle, cascade_minimize};
use numenomics_algo::compiler_reparam::{
    CompilerReparamConfig, FlattenedEvaluator, FlatteningBijection, NonCenterRule, RidgeEdge,
    fit_flattening_bijection,
};
use numenomics_algo::fep_graph::{FepEdgeSpec, FepGraphConfig, FepVertexSpec, run_fep_graph};
use numenomics_algo::genbayes::{
    CalibrationCriterion, GenBayesConfig, GenBayesReferenceData, GenBayesStatus, PointwiseEval,
    PointwiseLogLikOracle, SandwichMeatMode, run_genbayes,
};
use numenomics_algo::polished_inla::{
    PartitionMode, PolishedInlaConfig, run_polished_inla_hessian,
    run_polished_inla_hessian_parallel,
};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, HessianEvaluator, LocalOracle, OracleDescriptor,
    OracleError, OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_core::rng::{PhaseDomain, Substream};

// ============================================================================
// 1. GenBayes Parity & Adversarial Bad Conditions
// ============================================================================

struct LinearScoreOracle {
    dim: usize,
    n_obs: usize,
    scores: Vec<f64>,
    obs_neg_hessians: Option<Vec<f64>>,
    total_neg_hessian: Vec<f64>,
    prior_precision: Vec<f64>,
}

impl LinearScoreOracle {
    fn new(dim: usize, n_obs: usize, scale: f64, with_obs_h: bool, seed: u64) -> Self {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 11, 0);
        let mut scores = vec![0.0; n_obs * dim];
        rng.fill_normal_f64(&mut scores);
        for v in &mut scores {
            *v *= scale;
        }
        let mut total_neg_hessian = vec![0.0; dim * dim];
        let mut prior_precision = vec![0.0; dim * dim];
        for i in 0..dim {
            total_neg_hessian[i * dim + i] = n_obs as f64 * (1.2 + 0.05 * i as f64);
            prior_precision[i * dim + i] = 1.5;
            if i + 1 < dim {
                total_neg_hessian[i * dim + (i + 1)] = 0.1 * n_obs as f64;
                total_neg_hessian[(i + 1) * dim + i] = 0.1 * n_obs as f64;
            }
        }
        let obs_neg_hessians = if with_obs_h {
            let mut h = vec![0.0; n_obs * dim * dim];
            for i in 0..n_obs {
                let base = i * dim * dim;
                for a in 0..dim {
                    h[base + a * dim + a] = 1.2 + 0.05 * a as f64;
                    if a + 1 < dim {
                        h[base + a * dim + (a + 1)] = 0.1;
                        h[base + (a + 1) * dim + a] = 0.1;
                    }
                }
            }
            Some(h)
        } else {
            None
        };
        Self {
            dim,
            n_obs,
            scores,
            obs_neg_hessians,
            total_neg_hessian,
            prior_precision,
        }
    }
}

impl PointwiseLogLikOracle for LinearScoreOracle {
    fn dim(&self) -> usize {
        self.dim
    }
    fn n_obs(&self) -> usize {
        self.n_obs
    }
    fn evaluate_at(&self, _theta: &[f64]) -> Result<PointwiseEval, OracleError> {
        Ok(PointwiseEval {
            log_liks: vec![-1.0; self.n_obs],
            scores: self.scores.clone(),
            obs_neg_hessians: self.obs_neg_hessians.clone(),
            total_neg_hessian: self.total_neg_hessian.clone(),
            prior_precision: self.prior_precision.clone(),
        })
    }
}

fn make_genbayes_ref(dim: usize, n: usize, seed: u64) -> GenBayesReferenceData {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 12, 0);
    let mut draws = vec![0.0; n * dim];
    rng.fill_normal_f64(&mut draws);
    for v in &mut draws {
        *v *= 0.12;
    }
    let mut total_log_liks = vec![0.0; n];
    for (m, ll) in total_log_liks.iter_mut().enumerate() {
        let row = &draws[m * dim..(m + 1) * dim];
        let s2: f64 = row.iter().map(|x| x * x).sum();
        *ll = -10.0 * s2;
    }
    GenBayesReferenceData {
        dim,
        anchor_weights: vec![1.0],
        anchor_counts: vec![n],
        draws,
        total_log_liks,
    }
}

#[test]
fn genbayes_all_meat_modes_and_bad_conditions() {
    faer::set_global_parallelism(faer::Par::Seq);

    // 1. All 4 meat modes (Hc0, Hc2, BartlettHac L=0,1,8 + Andrews auto, ClusterCr1 with uneven/singleton clusters)
    //    and both CalibrationCriterion variants.
    let d = 6;
    let n_obs = 60;
    let reference = make_genbayes_ref(d, 300, 1001);
    let oracle = LinearScoreOracle::new(d, n_obs, 1.4, true, 1002);

    // Uneven cluster IDs including a singleton cluster (id 999).
    let mut cluster_ids = vec![0usize; n_obs];
    for (i, cid) in cluster_ids.iter_mut().enumerate() {
        *cid = if i == n_obs - 1 {
            999
        } else if i < 20 {
            10
        } else if i < 35 {
            20
        } else {
            30 + (i % 4)
        };
    }

    let modes = [
        SandwichMeatMode::Hc0,
        SandwichMeatMode::Hc2 { leverage_cap: 0.75 },
        SandwichMeatMode::BartlettHac { lag: Some(0) },
        SandwichMeatMode::BartlettHac { lag: Some(1) },
        SandwichMeatMode::BartlettHac { lag: Some(8) },
        SandwichMeatMode::BartlettHac { lag: None },
        SandwichMeatMode::ClusterCr1 { cluster_ids },
    ];

    for mode in &modes {
        for &criterion in &[
            CalibrationCriterion::MahalanobisTrace,
            CalibrationCriterion::Determinant,
        ] {
            let cfg = GenBayesConfig {
                w_min: 0.2,
                w_max: 2.0,
                n_grid: 8,
                meat_mode: mode.clone(),
                criterion,
                ..GenBayesConfig::default()
            };
            let out = run_genbayes(&reference, &oracle, &cfg).unwrap();
            assert_eq!(out.path.len(), 8);
            assert!(
                out.path.iter().all(|pt| pt.spd_ok && pt.ratio.is_some()),
                "expected finite SPD path for mode={mode:?}, criterion={criterion:?}"
            );
            assert!(out.mbar_residual < 1e-10);
        }
    }

    // 2. d = 1 edge case.
    let ref1 = make_genbayes_ref(1, 200, 1003);
    let ora1 = LinearScoreOracle::new(1, 40, 1.2, true, 1004);
    let out1 = run_genbayes(
        &ref1,
        &ora1,
        &GenBayesConfig {
            w_min: 0.2,
            w_max: 2.0,
            n_grid: 6,
            meat_mode: SandwichMeatMode::Hc2 { leverage_cap: 0.75 },
            ..GenBayesConfig::default()
        },
    )
    .unwrap();
    assert!(
        out1.path
            .iter()
            .all(|pt| pt.spd_ok && pt.ratio.unwrap() > 0.0)
    );

    // 3. Ill-conditioned / near-singular Hessian & correlation matrices -> SingularCovariance.
    let mut bad_ora = LinearScoreOracle::new(4, 20, 1.0, false, 1005);
    // Make total_neg_hessian + prior_precision rank-1 (all ones).
    bad_ora.total_neg_hessian.fill(1.0);
    bad_ora.prior_precision.fill(1.0);
    let ref4 = make_genbayes_ref(4, 150, 1006);
    let bad_out = run_genbayes(
        &ref4,
        &bad_ora,
        &GenBayesConfig {
            w_min: 0.3,
            w_max: 1.5,
            n_grid: 5,
            ..GenBayesConfig::default()
        },
    )
    .unwrap();
    assert_eq!(bad_out.status, GenBayesStatus::SingularCovariance);
    assert!(bad_out.calibrated_particles.is_none());

    // 4. w_min = 0.0 boundary error, plus BoundaryLow / BoundaryHigh refusal.
    let err_w0 = run_genbayes(
        &ref1,
        &ora1,
        &GenBayesConfig {
            w_min: 0.0,
            w_max: 1.0,
            n_grid: 4,
            ..GenBayesConfig::default()
        },
    );
    assert!(err_w0.is_err());

    let tiny_scores_ora = LinearScoreOracle::new(2, 40, 1e-4, false, 1007);
    let ref2 = make_genbayes_ref(2, 150, 1008);
    let bhigh = run_genbayes(
        &ref2,
        &tiny_scores_ora,
        &GenBayesConfig {
            w_min: 0.5,
            w_max: 1.5,
            n_grid: 5,
            ..GenBayesConfig::default()
        },
    )
    .unwrap();
    assert_eq!(bhigh.status, GenBayesStatus::BoundaryHigh);

    let huge_scores_ora = LinearScoreOracle::new(2, 40, 1e3, false, 1009);
    let blow = run_genbayes(
        &ref2,
        &huge_scores_ora,
        &GenBayesConfig {
            w_min: 0.5,
            w_max: 1.5,
            n_grid: 5,
            ..GenBayesConfig::default()
        },
    )
    .unwrap();
    assert_eq!(blow.status, GenBayesStatus::BoundaryLow);

    // 5. Disconnected MBAR anchors (extreme separation) -> MbarFailed.
    let mut disc_ref = make_genbayes_ref(2, 100, 1010);
    disc_ref.anchor_weights = vec![0.1, 2.0];
    disc_ref.anchor_counts = vec![50, 50];
    for i in 0..50 {
        disc_ref.total_log_liks[i] = -10_000.0;
    }
    for i in 50..100 {
        disc_ref.total_log_liks[i] = 0.0;
    }
    let disc_out = run_genbayes(&disc_ref, &tiny_scores_ora, &GenBayesConfig::default()).unwrap();
    assert_eq!(disc_out.status, GenBayesStatus::MbarFailed);
}

// ============================================================================
// 2. Polished INLA Parity, Bad Conditions & Serial/Parallel Bit-Identity
// ============================================================================

#[derive(Clone)]
struct CoupledGaussOracle {
    dim: usize,
    mean: Vec<f64>,
    prec: Vec<f64>,
}

impl CoupledGaussOracle {
    fn new(dim: usize, cond_ratio: f64) -> Self {
        let mean: Vec<f64> = (0..dim).map(|i| 0.2 * (i as f64) - 0.5).collect();
        let mut prec = vec![0.0; dim * dim];
        for i in 0..dim {
            let frac = if dim > 1 {
                (i as f64) / ((dim - 1) as f64)
            } else {
                0.0
            };
            prec[i * dim + i] = 1.0 + (cond_ratio - 1.0) * frac;
            if i + 1 < dim {
                let off = 0.25 * (prec[i * dim + i]).sqrt();
                prec[i * dim + (i + 1)] = off;
                prec[(i + 1) * dim + i] = off;
            }
        }
        Self { dim, mean, prec }
    }
}

struct CoupledGaussEval {
    oracle: CoupledGaussOracle,
}

impl DensityEvaluator for CoupledGaussEval {
    fn dim(&self) -> usize {
        self.oracle.dim
    }
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let d = self.oracle.dim;
        let mut q = 0.0;
        for i in 0..d {
            let di = theta[i] - self.oracle.mean[i];
            for j in 0..d {
                q += di * self.oracle.prec[i * d + j] * (theta[j] - self.oracle.mean[j]);
            }
        }
        Ok(EvalOutcome::Finite(-0.5 * q))
    }
}

impl GradEvaluator for CoupledGaussEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let d = self.oracle.dim;
        let mut q = 0.0;
        for i in 0..d {
            let mut acc = 0.0;
            for j in 0..d {
                acc += self.oracle.prec[i * d + j] * (theta[j] - self.oracle.mean[j]);
            }
            grad_out[i] = -acc;
            q += (theta[i] - self.oracle.mean[i]) * acc;
        }
        Ok(EvalOutcome::Finite(-0.5 * q))
    }
}

impl HessianEvaluator for CoupledGaussEval {
    fn log_density_hessian(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
        hess_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let out = self.log_density_grad(theta, grad_out)?;
        for (dst, &p) in hess_out.iter_mut().zip(self.oracle.prec.iter()) {
            *dst = -p;
        }
        Ok(out)
    }
}

impl LocalOracle for CoupledGaussOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: "coupled_gauss_inla".to_owned(),
            dim: self.dim,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD | CapabilitySet::HESSIAN,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: Some(DerivativeSource::Analytical),
            param_names: Vec::new(),
        }
    }
}

impl DensityOracle for CoupledGaussOracle {
    type Evaluator<'a>
        = CoupledGaussEval
    where
        Self: 'a;
    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(CoupledGaussEval {
            oracle: self.clone(),
        })
    }
}

impl SyncOracle for CoupledGaussOracle {
    type WorkerEvaluator = CoupledGaussEval;
    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(CoupledGaussEval {
            oracle: self.clone(),
        })
    }
}

#[test]
fn polished_inla_serial_parallel_bit_identical_and_bad_conditions() {
    faer::set_global_parallelism(faer::Par::Seq);

    // Test n_x=1, n_h=1, ill-conditioned precision (cond=1e4), non-multiple-of-64 particle counts,
    // and both standard IS + IMH-polish-triggered paths for exact serial == parallel bit-identity!
    let configs = [
        (1usize, 1usize, 10.0, 1usize, 100.0),
        (1, 1, 10.0, 63, 100.0),
        (6, 2, 1e4, 65, 100.0),
        (8, 3, 200.0, 130, -1.0), // polish_k_threshold = -1.0 forces IMH polish!
    ];
    for (idx, &(n_x, n_h, cond, n_draws, polish_thresh)) in configs.iter().enumerate() {
        let dim = n_x + n_h;
        let ora = CoupledGaussOracle::new(dim, cond);
        let plan = InferencePlan::weighted_importance(n_draws, 2000 + idx as u64);
        let cfg = PolishedInlaConfig {
            partition: PartitionMode::UserSupplied {
                latent_indices: (0..n_x).collect(),
                hyper_indices: (n_x..dim).collect(),
            },
            polish_k_threshold: polish_thresh,
            ..PolishedInlaConfig::default()
        };

        let prep_ser = plan.prepare(&ora, &ExecutionDevice::cpu()).unwrap();
        let prep_par = plan
            .prepare_parallel(&ora, &ExecutionDevice::cpu())
            .unwrap();
        let res_ser = run_polished_inla_hessian(prep_ser, &cfg).unwrap();
        let res_par = run_polished_inla_hessian_parallel(prep_par, &cfg).unwrap();

        let (
            ResultPayload::WeightedParticles {
                data: d_ser,
                diagnostics: diag_ser,
            },
            ResultPayload::WeightedParticles {
                data: d_par,
                diagnostics: diag_par,
            },
        ) = (res_ser.payload(), res_par.payload())
        else {
            panic!("expected WeightedParticles payload");
        };
        assert_eq!(d_ser.particles.len(), n_draws * dim);
        assert_eq!(d_ser.particles.as_ref(), d_par.particles.as_ref());
        assert_eq!(d_ser.log_weights.as_ref(), d_par.log_weights.as_ref());
        assert_eq!(d_ser.log_evidence_est, d_par.log_evidence_est);
        assert_eq!(diag_ser, diag_par);
    }
}

// ============================================================================
// 3. CompilerReparam Spectral Reconstruction, Forward/Pullback/Inverse Parity
// ============================================================================

#[derive(Clone)]
struct ExtremeSpectrumOracle {
    dim: usize,
    diag_prec: Vec<f64>,
}

impl ExtremeSpectrumOracle {
    fn new(dim: usize, min_eig: f64, max_eig: f64) -> Self {
        let diag_prec: Vec<f64> = (0..dim)
            .map(|i| {
                if dim <= 1 {
                    min_eig
                } else {
                    let t = (i as f64) / ((dim - 1) as f64);
                    (min_eig.ln() + t * (max_eig.ln() - min_eig.ln())).exp()
                }
            })
            .collect();
        Self { dim, diag_prec }
    }
}

struct ExtremeSpectrumEval {
    diag_prec: Vec<f64>,
}

impl DensityEvaluator for ExtremeSpectrumEval {
    fn dim(&self) -> usize {
        self.diag_prec.len()
    }
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let mut s = 0.0;
        for (i, &x) in theta.iter().enumerate() {
            s += self.diag_prec[i] * x * x;
        }
        Ok(EvalOutcome::Finite(-0.5 * s))
    }
}

impl GradEvaluator for ExtremeSpectrumEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let mut s = 0.0;
        for (i, &x) in theta.iter().enumerate() {
            let px = self.diag_prec[i] * x;
            s += x * px;
            grad_out[i] = -px;
        }
        Ok(EvalOutcome::Finite(-0.5 * s))
    }
}

impl LocalOracle for ExtremeSpectrumOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: "extreme_spectrum".to_owned(),
            dim: self.dim,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: Vec::new(),
        }
    }
}

impl DensityOracle for ExtremeSpectrumOracle {
    type Evaluator<'a>
        = ExtremeSpectrumEval
    where
        Self: 'a;
    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(ExtremeSpectrumEval {
            diag_prec: self.diag_prec.clone(),
        })
    }
}

#[test]
fn compiler_reparam_parity_roundtrip_and_extreme_eigenvalues() {
    faer::set_global_parallelism(faer::Par::Seq);

    // 1. Extreme eigenvalues (1e-6 .. 1e6) across d = 1, 2, 7, 32 (and 64 in release).
    let dims: &[usize] = if cfg!(debug_assertions) {
        &[1, 2, 7, 24]
    } else {
        &[1, 2, 7, 64]
    };
    for &d in dims {
        let ora = ExtremeSpectrumOracle::new(d, 1e-6, 1e6);
        let cfg = CompilerReparamConfig {
            enable_non_centering: false,
            enable_ridge_flattening: false,
            enable_affine_whitening: true,
            enable_affine_gate: false,
            max_opt_iters: 1,
            ..CompilerReparamConfig::default()
        };
        let (bij, _) = fit_flattening_bijection(&ora, None, &cfg).unwrap();
        assert!(bij.is_affine_active());
        let a = bij.aff_mat();
        let a_inv = bij.aff_inv();
        // Verify symmetry and A * A^{-1} == I.
        for i in 0..d {
            for j in 0..d {
                assert!((a[(i, j)] - a[(j, i)]).abs() < 1e-12);
                assert!((a_inv[(i, j)] - a_inv[(j, i)]).abs() < 1e-12);
                let mut dot_ij = 0.0;
                for k in 0..d {
                    dot_ij += a[(i, k)] * a_inv[(k, j)];
                }
                let eye = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot_ij - eye).abs() < 1e-9,
                    "A * A_inv != I at d={d}, ({i},{j}): {dot_ij}"
                );
            }
        }

        // Exact parity on forward_into, inverse_into, pullback_grad_into, and FlattenedEvaluator.
        let mut rng = Substream::new(3000 + d as u64, PhaseDomain::Production, 1, 0);
        let mut z = vec![0.0; d];
        rng.fill_normal_f64(&mut z);
        let mut theta = vec![0.0; d];
        bij.forward_into(&z, &mut theta).unwrap();

        // Scalar reference forward: loc + A * z.
        for i in 0..d {
            let mut acc = bij.loc()[i];
            for j in 0..d {
                acc += a[(i, j)] * z[j];
            }
            assert!((theta[i] - acc).abs() <= 1e-12 * acc.abs().max(1.0));
        }

        // Round-trip inverse(forward(z)) == z.
        let mut z_back = vec![0.0; d];
        bij.inverse_into(&theta, &mut z_back).unwrap();
        for i in 0..d {
            assert!(
                (z_back[i] - z[i]).abs() < 1e-9,
                "round-trip mismatch at d={d}, i={i}: {} vs {}",
                z_back[i],
                z[i]
            );
        }

        // Pullback gradient parity via FlattenedEvaluator vs scalar A^T g_theta.
        let inner = ora.acquire_evaluator().unwrap();
        let mut flat = FlattenedEvaluator::new(inner, Arc::new(bij.clone()));
        let mut grad_flat = vec![0.0; d];
        let EvalOutcome::Finite(lp_flat) = flat.log_density_grad(&z, &mut grad_flat).unwrap()
        else {
            panic!("expected finite flattened eval");
        };
        let mut raw_eval = ora.acquire_evaluator().unwrap();
        let mut g_theta = vec![0.0; d];
        let EvalOutcome::Finite(lp_theta) =
            raw_eval.log_density_grad(&theta, &mut g_theta).unwrap()
        else {
            panic!("expected finite raw eval");
        };
        let mut grad_pb = vec![0.0; d];
        let ld = bij.pullback_grad_into(&z, &g_theta, &mut grad_pb).unwrap();
        assert!((lp_flat - (lp_theta + ld)).abs() <= 1e-11 * lp_flat.abs().max(1.0));
        for j in 0..d {
            let mut ref_gj = 0.0;
            for i in 0..d {
                ref_gj += a[(i, j)] * g_theta[i];
            }
            assert!((grad_flat[j] - ref_gj).abs() <= 1e-11 * ref_gj.abs().max(1.0));
            assert!((grad_pb[j] - ref_gj).abs() <= 1e-11 * ref_gj.abs().max(1.0));
        }
    }

    // 2. Composed layers (NonCenterRule + RidgeEdge + dense lower-triangular affine) + heap fallback d=520!
    for &d in &[7usize, 520usize] {
        let mut chol = Mat::zeros(d, d);
        for i in 0..d {
            chol[(i, i)] = 1.1 + 0.001 * (i % 13) as f64;
            if i > 0 {
                chol[(i, i - 1)] = 0.05;
            }
        }
        let loc: Vec<f64> = (0..d).map(|i| -0.3 + 0.002 * i as f64).collect();
        let nc = vec![NonCenterRule {
            child: 2,
            scale_parent: 0,
            lambda: 0.4,
            beta_shift: -0.1,
            loc_parent: Some(1),
            loc_weight: 0.5,
            loc_offset: 0.2,
        }];
        let ridges = vec![RidgeEdge {
            parent: 3,
            child: 4,
            quad_coeff: 0.25,
            offset: -0.1,
        }];
        let bij = FlatteningBijection::new(d, nc, ridges, loc, chol, true).unwrap();
        let mut rng = Substream::new(3500 + d as u64, PhaseDomain::Production, 2, 0);
        let mut z = vec![0.0; d];
        rng.fill_normal_f64(&mut z);
        for v in &mut z {
            *v *= 0.3;
        }
        let mut theta = vec![0.0; d];
        let mut z_rt = vec![0.0; d];
        bij.forward_into(&z, &mut theta).unwrap();
        bij.inverse_into(&theta, &mut z_rt).unwrap();
        for i in 0..d {
            assert!(
                (z_rt[i] - z[i]).abs() < 1e-12,
                "composed round-trip failed at d={d}, i={i}"
            );
        }
    }
}

// ============================================================================
// 4. FEP Graph End-to-End Trans-Dimensional Lifting Parity
// ============================================================================

#[test]
fn fep_graph_trans_dimensional_lifting_end_to_end() {
    faer::set_global_parallelism(faer::Par::Seq);

    let mut rng = Substream::new(4001, PhaseDomain::Pilot, 1, 0);
    let n_draws = 120usize;
    let dim_s = 4usize;
    let dim_p = 3usize;
    let dim_v = dim_s + dim_p;

    let mut draws_u = vec![0.0; n_draws * dim_s];
    rng.fill_normal_f64(&mut draws_u);
    let mut draws_v = vec![0.0; n_draws * dim_v];
    rng.fill_normal_f64(&mut draws_v);
    for t in 0..n_draws {
        for p in 0..dim_p {
            draws_v[t * dim_v + dim_s + p] += 0.35 * draws_v[t * dim_v + (p % dim_s)];
        }
    }

    let names_u: Vec<String> = (0..dim_s).map(|i| format!("s{i}")).collect();
    let mut names_v = names_u.clone();
    for p in 0..dim_p {
        names_v.push(format!("p{p}"));
    }

    // Standard Gaussian log-densities (exact Lebesgue normalizers differ by 0 => true delta = 0).
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let mut vertices = vec![
        FepVertexSpec {
            id: "M0".to_owned(),
            param_names: names_u,
            draws: &draws_u,
            n_draws,
            density_semantics: DensitySemantics::exact_lebesgue(),
            log_density: Box::new(move |x: &[f64]| {
                let s2: f64 = x.iter().map(|v| v * v).sum();
                Ok(EvalOutcome::Finite(
                    -(x.len() as f64) * half_ln_2pi - 0.5 * s2,
                ))
            }),
        },
        FepVertexSpec {
            id: "M1".to_owned(),
            param_names: names_v,
            draws: &draws_v,
            n_draws,
            density_semantics: DensitySemantics::exact_lebesgue(),
            log_density: Box::new(move |x: &[f64]| {
                let s2: f64 = x.iter().map(|v| v * v).sum();
                Ok(EvalOutcome::Finite(
                    -(x.len() as f64) * half_ln_2pi - 0.5 * s2,
                ))
            }),
        },
    ];
    let edges = vec![FepEdgeSpec { u: 0, v: 1 }];
    let cfg = FepGraphConfig {
        tier_c_overlap_threshold: 0.0,
        ..FepGraphConfig::default()
    };
    let out = run_fep_graph(&mut vertices, &edges, &cfg).unwrap();
    assert_eq!(out.edge_diagnostics.len(), 1);
    assert!(out.edge_diagnostics[0].raw_delta.is_finite());
    assert!(out.edge_diagnostics[0].raw_delta.abs() < 1.5);
}

// ============================================================================
// 5. CascadeOpt End-to-End Parity & Bad Conditions
// ============================================================================

#[test]
fn cascade_opt_end_to_end_grad_and_cmaes() {
    faer::set_global_parallelism(faer::Par::Seq);

    // Gradient mode (exercises basin_search -> isotropic_centre + solve_spd + smoothed_gradient).
    let d = 12usize;
    let target: Vec<f64> = (0..d).map(|i| -0.5 + 0.08 * i as f64).collect();
    let t_clone = target.clone();
    let mut grad_ora = FnGradOracle(move |x: &[f64], g: &mut [f64]| {
        let mut f = 0.0;
        for i in 0..x.len() {
            let diff = x[i] - t_clone[i];
            let s = 1.0 + 0.1 * i as f64;
            f += 0.5 * s * diff * diff;
            g[i] = s * diff;
        }
        f
    });
    let cfg_g = CascadeOptConfig::new(vec![-3.0; d], vec![3.0; d], 1500);
    let res_g = cascade_minimize(&mut grad_ora, &cfg_g).unwrap();
    assert!(res_g.best_f < 1e-8, "grad mode best_f={}", res_g.best_f);

    // Value-only CMA-ES mode (n = 1, 2, 17).
    for &dim in &[1usize, 2, 17] {
        let mut val_ora =
            FnOracle(|x: &[f64]| x.iter().map(|&v| (v - 0.2) * (v - 0.2)).sum::<f64>());
        let mut cfg_v = CascadeOptConfig::new(vec![-2.0; dim], vec![2.0; dim], 600);
        cfg_v.use_gradient = false;
        let res_v = cascade_minimize(&mut val_ora, &cfg_v).unwrap();
        assert!(res_v.best_f.is_finite());
        assert!(res_v.best_f < 0.5 * dim as f64);
    }
}

// ============================================================================
// Ignored Release Benchmark for `compiler_reparam`
// ============================================================================

#[test]
#[ignore = "release benchmark"]
fn bench_compiler_reparam_win20() {
    faer::set_global_parallelism(faer::Par::Seq);

    for &d in &[64usize, 128, 256, 512] {
        let ora = ExtremeSpectrumOracle::new(d, 1.0, 11.0);
        let cfg = CompilerReparamConfig {
            enable_non_centering: false,
            enable_ridge_flattening: false,
            enable_affine_whitening: true,
            enable_affine_gate: false,
            max_opt_iters: 1,
            ..CompilerReparamConfig::default()
        };

        let (bij, _) = fit_flattening_bijection(&ora, None, &cfg).unwrap();
        assert!(bij.is_affine_active());
        let iters_fit = if d >= 512 {
            3
        } else if d >= 256 {
            5
        } else {
            10
        };
        let t0 = Instant::now();
        for _ in 0..iters_fit {
            let (b, diag) = fit_flattening_bijection(&ora, None, &cfg).unwrap();
            black_box(b.aff_mat()[(0, 0)]);
            black_box(diag.kappa_before);
        }
        let ms_fit = t0.elapsed().as_secs_f64() * 1e3 / f64::from(iters_fit);
        println!("COMPILER_REPARAM fit_flattening_bijection d={d}: {ms_fit:.3} ms");

        let inner = ora.acquire_evaluator().unwrap();
        let mut flat = FlattenedEvaluator::new(inner, Arc::new(bij.clone()));
        let mut rng = Substream::new(600 + d as u64, PhaseDomain::Production, 1, 0);
        let mut z = vec![0.0; d];
        rng.fill_normal_f64(&mut z);
        let mut grad = vec![0.0; d];
        let _ = black_box(flat.log_density_grad(&z, &mut grad).unwrap());
        let iters_lf = if d >= 512 { 3 } else { 5 };
        let t1 = Instant::now();
        for _ in 0..iters_lf {
            for _ in 0..1000 {
                let out = flat.log_density_grad(&z, &mut grad).unwrap();
                black_box(out);
                black_box(grad[0]);
            }
        }
        let ms_lf = t1.elapsed().as_secs_f64() * 1e3 / f64::from(iters_lf);
        println!("COMPILER_REPARAM leapfrog_1000_fwd_pullback d={d}: {ms_lf:.3} ms");

        let mut theta = vec![0.0; d];
        bij.forward_into(&z, &mut theta).unwrap();
        let mut z_back = vec![0.0; d];
        let t2 = Instant::now();
        for _ in 0..iters_lf {
            for _ in 0..1000 {
                bij.inverse_into(&theta, &mut z_back).unwrap();
                black_box(z_back[0]);
            }
        }
        let ms_inv = t2.elapsed().as_secs_f64() * 1e3 / f64::from(iters_lf);
        println!("COMPILER_REPARAM inverse_into_1000 d={d}: {ms_inv:.3} ms");
    }
}
