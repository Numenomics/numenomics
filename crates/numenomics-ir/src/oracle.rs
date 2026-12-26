//! `numenomics-core` oracle adapters over a [`FactorGraph`] (typically the reduced marginal
//! graph of a [`crate::planner::CompiledModelPlan`]).
//!
//! Purely continuous graphs supported by [`CompiledDensity`] are compiled once on construction
//! so every [`GraphEvaluator`] runs batched SIMD reverse-mode / QR-reduced evaluations with its
//! own zero-allocation [`DensityScratch`]. Graphs with discrete coordinates, uncovered factor
//! kinds, or non-finite / out-of-support evaluations fall back identically to
//! [`FactorGraph::eval_log_density_mixed`] / [`FactorGraph::eval_log_density_grad_mixed`].
//!
//! The graph is pure, allocation-free-on-hot-path Rust with exact derivatives, so the oracle
//! advertises `ConcurrentWorkers` affinity and `ExactAd` gradients. Outcome mapping: `-inf` is
//! [`EvalOutcome::OutsideSupport`]; `NaN` / `+inf` is [`OracleError::NonFiniteOutput`]; IR
//! evaluation errors are [`OracleError::DomainError`].

use std::sync::Arc;

use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, NormalizationProvenance,
    OracleDescriptor, OracleError, OracleKind, SyncOracle,
};
use numenomics_core::rng::Substream;

use crate::compiled_density::{CompiledDensity, DensityScratch};
use crate::error::IrError;
use crate::graph::FactorGraph;

fn compile_continuous(graph: &FactorGraph) -> Option<Arc<CompiledDensity>> {
    if graph.n_discrete() > 0 {
        return None;
    }
    CompiledDensity::compile(graph).ok().map(Arc::new)
}

/// Density oracle over an owned, shareable factor graph.
#[derive(Clone, Debug)]
pub struct GraphOracle {
    graph: Arc<FactorGraph>,
    compiled: Option<Arc<CompiledDensity>>,
    name: String,
    disc: Vec<i64>,
}

impl GraphOracle {
    /// Wrap a graph. Discrete variables left in the graph (if any) are held at `disc`
    /// (default: the lower end of each support) and the density is conditional on them.
    #[must_use]
    pub fn new(graph: Arc<FactorGraph>, name: &str) -> Self {
        let mut disc = vec![0; graph.n_discrete()];
        for b in graph.blocks() {
            if let (Some(o), crate::schema::VarType::Ordinal { lo, .. }) = (b.disc_offset, &b.ty) {
                for d in &mut disc[o..o + b.con_dim] {
                    *d = *lo;
                }
            }
        }
        let compiled = compile_continuous(&graph);
        Self {
            graph,
            compiled,
            name: name.into(),
            disc,
        }
    }

    /// Fix the conditioning assignment of remaining discrete variables.
    ///
    /// # Errors
    /// Returns [`IrError::DimensionMismatch`] on a length mismatch.
    pub fn with_discrete(mut self, disc: Vec<i64>) -> Result<Self, IrError> {
        if disc.len() != self.graph.n_discrete() {
            return Err(IrError::DimensionMismatch {
                expected: self.graph.n_discrete(),
                actual: disc.len(),
            });
        }
        self.disc = disc;
        Ok(self)
    }

    /// Underlying graph.
    #[must_use]
    pub fn graph(&self) -> &FactorGraph {
        &self.graph
    }

    /// Whether continuous evaluations use the compiled [`CompiledDensity`] fast path.
    #[must_use]
    pub fn is_compiled(&self) -> bool {
        self.compiled.is_some()
    }

    fn evaluator(&self) -> GraphEvaluator {
        GraphEvaluator {
            graph: Arc::clone(&self.graph),
            compiled: self.compiled.as_ref().map(Arc::clone),
            scratch: DensityScratch::default(),
            disc: self.disc.clone(),
        }
    }
}

impl LocalOracle for GraphOracle {
    fn descriptor(&self) -> OracleDescriptor {
        let mut sem = DensitySemantics::exact_lebesgue();
        if self.graph.has_opaque() {
            sem.normalization = NormalizationProvenance::Unknown;
        }
        OracleDescriptor {
            name: self.name.clone(),
            dim: self.graph.dim(),
            kind: OracleKind::Density(sem),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY
                | CapabilitySet::GRAD
                | CapabilitySet::CONSTRAIN
                | CapabilitySet::WHITEBOX_DAG,
            grad_source: Some(DerivativeSource::ExactAd),
            hessian_source: None,
            param_names: self.graph.coord_names(),
        }
    }
}

impl DensityOracle for GraphOracle {
    type Evaluator<'a> = GraphEvaluator;

    fn acquire_evaluator(&self) -> Result<GraphEvaluator, OracleError> {
        Ok(self.evaluator())
    }
}

impl SyncOracle for GraphOracle {
    type WorkerEvaluator = GraphEvaluator;

    fn spawn_worker_evaluator(&self) -> Result<GraphEvaluator, OracleError> {
        Ok(self.evaluator())
    }
}

/// Owned evaluator (`Send + 'static`).
#[derive(Clone, Debug)]
pub struct GraphEvaluator {
    graph: Arc<FactorGraph>,
    compiled: Option<Arc<CompiledDensity>>,
    scratch: DensityScratch,
    disc: Vec<i64>,
}

fn map_err(e: IrError) -> OracleError {
    match e {
        IrError::DimensionMismatch { expected, actual } => {
            OracleError::DimensionMismatch { expected, actual }
        }
        other => OracleError::DomainError {
            message: other.to_string(),
        },
    }
}

fn classify(lp: f64) -> Result<EvalOutcome<f64>, OracleError> {
    if lp.is_nan() || lp == f64::INFINITY {
        Err(OracleError::NonFiniteOutput {
            detail: format!("log-density {lp}"),
        })
    } else if lp == f64::NEG_INFINITY {
        Ok(EvalOutcome::OutsideSupport)
    } else {
        Ok(EvalOutcome::Finite(lp))
    }
}

impl GraphEvaluator {
    fn check(&self, theta: &[f64]) -> Result<(), OracleError> {
        if theta.len() == self.graph.dim() {
            Ok(())
        } else {
            Err(OracleError::DimensionMismatch {
                expected: self.graph.dim(),
                actual: theta.len(),
            })
        }
    }
}

impl DensityEvaluator for GraphEvaluator {
    fn dim(&self) -> usize {
        self.graph.dim()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        self.check(theta)?;
        if let Some(compiled) = &self.compiled {
            let lp = compiled.log_density(theta, &mut self.scratch);
            if lp.is_finite() {
                return Ok(EvalOutcome::Finite(lp));
            }
        }
        classify(
            self.graph
                .eval_log_density_mixed(theta, &self.disc)
                .map_err(map_err)?,
        )
    }

    fn constrain(
        &mut self,
        theta_unc: &[f64],
        _include_tp: bool,
        _include_gq: bool,
        _substream: Option<&mut Substream>,
        out: &mut [f64],
    ) -> Result<(), OracleError> {
        self.check(theta_unc)?;
        let (slots, _) = self
            .graph
            .constrain_generic::<f64>(theta_unc, &self.disc)
            .map_err(map_err)?;
        if out.len() != slots.len() {
            return Err(OracleError::DimensionMismatch {
                expected: slots.len(),
                actual: out.len(),
            });
        }
        out.copy_from_slice(&slots);
        Ok(())
    }
}

impl GradEvaluator for GraphEvaluator {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.check(theta)?;
        if grad_out.len() != theta.len() {
            return Err(OracleError::DimensionMismatch {
                expected: theta.len(),
                actual: grad_out.len(),
            });
        }
        if let Some(compiled) = &self.compiled {
            let lp = compiled.log_density_grad(theta, grad_out, &mut self.scratch);
            if lp.is_finite() {
                return Ok(EvalOutcome::Finite(lp));
            }
        }
        let lp = self
            .graph
            .eval_log_density_grad_mixed(theta, &self.disc, grad_out)
            .map_err(map_err)?;
        let out = classify(lp)?;
        if matches!(out, EvalOutcome::Finite(_)) && grad_out.iter().any(|g| !g.is_finite()) {
            return Err(OracleError::NonFiniteOutput {
                detail: "non-finite gradient".into(),
            });
        }
        Ok(out)
    }
}
