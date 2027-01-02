//! Win #20 (10WH) permanent parity and adversarial bad-conditions test suite
//! for `Par::Seq` BLAS-3 kernels across `polished_inla` and `cascade_opt`.

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::needless_range_loop
)]

#[cfg(feature = "cascade-opt")]
use numenomics_algo::cascade_opt::{CascadeOptConfig, FnGradOracle, FnOracle, cascade_minimize};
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

// ============================================================================
// 1. Polished INLA Parity, Bad Conditions & Serial/Parallel Bit-Identity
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
// 2. CascadeOpt End-to-End Parity & Bad Conditions
// ============================================================================

#[cfg(feature = "cascade-opt")]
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
