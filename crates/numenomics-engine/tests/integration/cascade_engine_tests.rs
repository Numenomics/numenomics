//! Integration tests verifying bit-identical reproducibility between `run_cascade_local`,
//! 1-thread `run_cascade_parallel`, and 4-thread `run_cascade_parallel` across
//! `Tier0DefensiveIS`, `TemperedSmc`, and `FlattenedNuts` routes.

use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind, SyncOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_engine::{CascadeConfig, CascadeRoute, run_cascade_local, run_cascade_parallel};

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

#[derive(Clone, Debug)]
struct SyncFunnelOracle;

#[derive(Clone, Debug)]
struct SyncFunnelEval;

impl LocalOracle for SyncFunnelOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: "sync_funnel_5d".to_owned(),
            dim: 5,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: (0..5).map(|i| format!("x_{i}")).collect(),
        }
    }
}

impl DensityEvaluator for SyncFunnelEval {
    fn dim(&self) -> usize {
        5
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let mut g = [0.0; 5];
        self.log_density_grad(theta, &mut g)
    }
}

impl GradEvaluator for SyncFunnelEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let v = theta[0];
        if v.abs() > 50.0 {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let inv_var = (-v).exp();
        let mut lp = -HALF_LN_2PI - 3.0_f64.ln() - 0.5 * v * v / 9.0;
        let mut sum_x2 = 0.0;
        for i in 1..5 {
            let xi = theta[i];
            sum_x2 += xi * xi;
            lp += -HALF_LN_2PI - 0.5 * v - 0.5 * xi * xi * inv_var;
            grad_out[i] = -xi * inv_var;
        }
        grad_out[0] = -v / 9.0 - 2.0 + 0.5 * sum_x2 * inv_var;
        Ok(EvalOutcome::Finite(lp))
    }
}

impl DensityOracle for SyncFunnelOracle {
    type Evaluator<'a> = SyncFunnelEval;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(SyncFunnelEval)
    }
}

impl SyncOracle for SyncFunnelOracle {
    type WorkerEvaluator = SyncFunnelEval;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(SyncFunnelEval)
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn cascade_local_vs_parallel_bit_identical_tier0_smc_and_nuts() {
    let oracle = SyncFunnelOracle;
    let device = ExecutionDevice::cpu();
    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread rayon pool");
    let pool_4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4-thread rayon pool");

    // 1. Tier0DefensiveIS route bit-identity (local vs 1-thread vs 4-thread pool).
    let plan_t0 = InferencePlan::nuts(4, 150, 150, 2026);
    let cfg_t0 = CascadeConfig {
        force_route: Some(CascadeRoute::Tier0DefensiveIS),
        ..CascadeConfig::default()
    };
    let local_t0 = run_cascade_local(plan_t0.prepare(&oracle, &device).unwrap(), &cfg_t0).unwrap();
    let par1_t0 = pool_1.install(|| {
        run_cascade_parallel(plan_t0.prepare_parallel(&oracle, &device).unwrap(), &cfg_t0).unwrap()
    });
    let par4_t0 = pool_4.install(|| {
        run_cascade_parallel(plan_t0.prepare_parallel(&oracle, &device).unwrap(), &cfg_t0).unwrap()
    });

    for par_t0 in [&par1_t0, &par4_t0] {
        assert_eq!(local_t0.route, par_t0.route);
        assert_eq!(local_t0.eval_count, par_t0.eval_count);
        match (local_t0.result.payload(), par_t0.result.payload()) {
            (
                ResultPayload::WeightedParticles { data: a, .. },
                ResultPayload::WeightedParticles { data: b, .. },
            ) => {
                assert_eq!(a.particles.len(), b.particles.len());
                for (x, y) in a.particles.iter().zip(b.particles.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits(), "Tier0 particle bits differed");
                }
                for (x, y) in a.log_weights.iter().zip(b.log_weights.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits(), "Tier0 log_weight bits differed");
                }
            }
            _ => panic!("expected WeightedParticles for Tier0"),
        }
    }

    // 2. TemperedSmc route bit-identity (local vs 1-thread vs 4-thread pool).
    let plan_smc = InferencePlan::nuts(2, 100, 128, 2028);
    let cfg_smc = CascadeConfig {
        force_route: Some(CascadeRoute::TemperedSmc),
        ..CascadeConfig::default()
    };
    let local_smc =
        run_cascade_local(plan_smc.prepare(&oracle, &device).unwrap(), &cfg_smc).unwrap();
    let par1_smc = pool_1.install(|| {
        run_cascade_parallel(
            plan_smc.prepare_parallel(&oracle, &device).unwrap(),
            &cfg_smc,
        )
        .unwrap()
    });
    let par4_smc = pool_4.install(|| {
        run_cascade_parallel(
            plan_smc.prepare_parallel(&oracle, &device).unwrap(),
            &cfg_smc,
        )
        .unwrap()
    });

    for par_smc in [&par1_smc, &par4_smc] {
        assert_eq!(local_smc.route, par_smc.route);
        assert_eq!(local_smc.eval_count, par_smc.eval_count);
        assert_eq!(
            local_smc.companion_log_evidence.map(f64::to_bits),
            par_smc.companion_log_evidence.map(f64::to_bits),
            "TemperedSmc log_evidence bits differed"
        );
        match (local_smc.result.payload(), par_smc.result.payload()) {
            (
                ResultPayload::WeightedParticles { data: a, .. },
                ResultPayload::WeightedParticles { data: b, .. },
            ) => {
                assert_eq!(a.particles.len(), b.particles.len());
                for (x, y) in a.particles.iter().zip(b.particles.iter()) {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "TemperedSmc particle bits differed"
                    );
                }
                for (x, y) in a.log_weights.iter().zip(b.log_weights.iter()) {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "TemperedSmc log_weight bits differed"
                    );
                }
            }
            _ => panic!("expected WeightedParticles for TemperedSmc"),
        }
    }

    // 3. FlattenedNuts route bit-identity (local vs 1-thread vs 4-thread pool).
    let plan_nuts = InferencePlan::nuts(4, 150, 150, 2027);
    let cfg_nuts = CascadeConfig {
        force_route: Some(CascadeRoute::FlattenedNuts),
        ..CascadeConfig::default()
    };
    let local_nuts =
        run_cascade_local(plan_nuts.prepare(&oracle, &device).unwrap(), &cfg_nuts).unwrap();
    let par1_nuts = pool_1.install(|| {
        run_cascade_parallel(
            plan_nuts.prepare_parallel(&oracle, &device).unwrap(),
            &cfg_nuts,
        )
        .unwrap()
    });
    let par4_nuts = pool_4.install(|| {
        run_cascade_parallel(
            plan_nuts.prepare_parallel(&oracle, &device).unwrap(),
            &cfg_nuts,
        )
        .unwrap()
    });

    for par_nuts in [&par1_nuts, &par4_nuts] {
        assert_eq!(local_nuts.route, par_nuts.route);
        assert_eq!(local_nuts.eval_count, par_nuts.eval_count);
        match (local_nuts.result.payload(), par_nuts.result.payload()) {
            (
                ResultPayload::ChainDraws { data: a, .. },
                ResultPayload::ChainDraws { data: b, .. },
            ) => {
                assert_eq!(a.draws_unconstrained().len(), b.draws_unconstrained().len());
                for (x, y) in a
                    .draws_unconstrained()
                    .iter()
                    .zip(b.draws_unconstrained().iter())
                {
                    assert_eq!(x.to_bits(), y.to_bits(), "FlattenedNuts draw bits differed");
                }
            }
            _ => panic!("expected ChainDraws for FlattenedNuts"),
        }
    }
}
