//! Custom `SyncOracle` example: 2D Bayesian linear regression sampled with multi-chain NUTS.

use std::error::Error;
use std::sync::Arc;

use numenomics_engine::core::oracle::{DensitySemantics, DerivativeSource, OracleKind};
use numenomics_engine::{
    CapabilitySet, DensityEvaluator, DensityOracle, EvalOutcome, ExecutionAffinity,
    ExecutionDevice, GradEvaluator, LocalOracle, NutsConfig, NutsPlan, OracleDescriptor,
    OracleError, ResultPayload, SyncOracle, run_nuts_plan_parallel,
};

#[derive(Clone, Debug)]
struct BayesianLinearRegression {
    data: Arc<[(f64, f64)]>,
    sigma: f64,
    prior_sd: f64,
}

impl BayesianLinearRegression {
    fn new(data: Vec<(f64, f64)>, sigma: f64, prior_sd: f64) -> Self {
        Self {
            data: Arc::from(data),
            sigma,
            prior_sd,
        }
    }
}

#[derive(Clone, Debug)]
struct RegressionEvaluator {
    data: Arc<[(f64, f64)]>,
    inv_sigma2: f64,
    inv_prior_var: f64,
    log_norm_const: f64,
}

impl RegressionEvaluator {
    fn from_oracle(oracle: &BayesianLinearRegression) -> Self {
        let two_pi = 2.0 * std::f64::consts::PI;
        #[allow(clippy::cast_precision_loss)]
        let n = oracle.data.len() as f64;
        let log_prior_norm = -(two_pi * oracle.prior_sd * oracle.prior_sd).ln();
        let log_lik_norm = -n * (oracle.sigma * two_pi.sqrt()).ln();
        Self {
            data: Arc::clone(&oracle.data),
            inv_sigma2: 1.0 / (oracle.sigma * oracle.sigma),
            inv_prior_var: 1.0 / (oracle.prior_sd * oracle.prior_sd),
            log_norm_const: log_prior_norm + log_lik_norm,
        }
    }
}

impl LocalOracle for BayesianLinearRegression {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: "bayesian_linear_regression".to_owned(),
            dim: 2,
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: vec!["alpha".to_owned(), "beta".to_owned()],
        }
    }
}

impl DensityOracle for BayesianLinearRegression {
    type Evaluator<'a>
        = RegressionEvaluator
    where
        Self: 'a;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(RegressionEvaluator::from_oracle(self))
    }
}

impl SyncOracle for BayesianLinearRegression {
    type WorkerEvaluator = RegressionEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(RegressionEvaluator::from_oracle(self))
    }
}

impl DensityEvaluator for RegressionEvaluator {
    fn dim(&self) -> usize {
        2
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if theta.len() != 2 {
            return Err(OracleError::DimensionMismatch {
                expected: 2,
                actual: theta.len(),
            });
        }
        let [alpha, beta] = [theta[0], theta[1]];
        let log_prior = -0.5 * (alpha * alpha + beta * beta) * self.inv_prior_var;
        let sse: f64 = self
            .data
            .iter()
            .map(|&(x, y)| {
                let r = y - (alpha + beta * x);
                r * r
            })
            .sum();
        Ok(EvalOutcome::Finite(
            self.log_norm_const + log_prior - 0.5 * sse * self.inv_sigma2,
        ))
    }
}

impl GradEvaluator for RegressionEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if theta.len() != 2 {
            return Err(OracleError::DimensionMismatch {
                expected: 2,
                actual: theta.len(),
            });
        }
        if grad_out.len() != 2 {
            return Err(OracleError::DimensionMismatch {
                expected: 2,
                actual: grad_out.len(),
            });
        }
        let [alpha, beta] = [theta[0], theta[1]];
        let log_prior = -0.5 * (alpha * alpha + beta * beta) * self.inv_prior_var;
        let mut sse = 0.0;
        let mut g_alpha = -alpha * self.inv_prior_var;
        let mut g_beta = -beta * self.inv_prior_var;

        for &(x, y) in self.data.iter() {
            let r = y - (alpha + beta * x);
            sse += r * r;
            g_alpha += r * self.inv_sigma2;
            g_beta += r * x * self.inv_sigma2;
        }

        grad_out[0] = g_alpha;
        grad_out[1] = g_beta;
        Ok(EvalOutcome::Finite(
            self.log_norm_const + log_prior - 0.5 * sse * self.inv_sigma2,
        ))
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // Synthetic observations from y = 1.5 + 2.0 * x + N(0, 0.5^2).
    let observations = vec![
        (-2.0, -2.4),
        (-1.0, -0.6),
        (0.0, 1.6),
        (1.0, 3.4),
        (2.0, 5.5),
    ];
    let oracle = BayesianLinearRegression::new(observations, 0.5, 5.0);

    let plan = NutsPlan::new(4, 200, 400, 42);
    let prepared = plan.prepare_parallel(&oracle, &ExecutionDevice::cpu())?;
    let result = run_nuts_plan_parallel(prepared, &NutsConfig::default())?;

    if let ResultPayload::ChainDraws { data, diagnostics } = result.payload() {
        println!(
            "NUTS completed: {} chains x {} draws ({} divergent)",
            data.n_chains(),
            data.n_draws(),
            diagnostics.n_divergent,
        );
        #[allow(clippy::cast_precision_loss)]
        let total = (data.n_draws() * data.n_chains()) as f64;
        for (p, name) in data.param_names().iter().enumerate() {
            let mut sum = 0.0;
            for c in 0..data.n_chains() {
                for d in 0..data.n_draws() {
                    if let Some(v) = data.get(d, c, p) {
                        sum += v;
                    }
                }
            }
            println!(
                "  {name:<6} mean={:+.4}  rhat={:.4}  ess_bulk={:.1}  ess_tail={:.1}",
                sum / total,
                diagnostics.split_rank_rhat[p],
                diagnostics.ess_bulk[p],
                diagnostics.ess_tail[p],
            );
        }
    }

    Ok(())
}
