//! Shared integration test helpers for `numenomics-cascade` shard B.

use std::sync::{Arc, Mutex};

use numenomics_cascade::cascade::engine::TraceSink;
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
use serde_json::Value;

#[derive(Clone, Default)]
pub struct RecordingTrace {
    events: Arc<Mutex<Vec<(String, Value)>>>,
}

impl TraceSink for RecordingTrace {
    fn event(&self, name: &str, data: Value) {
        self.events.lock().unwrap().push((name.to_owned(), data));
    }

    fn history(&self, _stage: &str, _chain: usize, _positions: &[Vec<f64>], _grads: &[Vec<f64>]) {}
}

impl RecordingTrace {
    pub fn events(&self) -> Vec<(String, Value)> {
        self.events.lock().unwrap().clone()
    }
}

pub fn max_rhat(chains: &[Vec<Vec<f64>>]) -> f64 {
    let d = chains[0][0].len();
    let mut worst = 0.0_f64;
    for j in 0..d {
        let cols: Vec<Vec<f64>> = chains
            .iter()
            .map(|ch| ch.iter().map(|x| x[j]).collect())
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let rh = rank_split_rhat(&refs).value;
        if rh.is_finite() {
            worst = worst.max(rh);
        }
    }
    worst
}

pub fn min_bulk_ess_and_max_rhat(chains: &[Vec<Vec<f64>>]) -> (f64, f64) {
    if chains.is_empty() || chains[0].is_empty() {
        return (0.0, f64::NAN);
    }
    let d = chains[0][0].len();
    let mut min_ess = f64::INFINITY;
    let mut worst_rhat = 0.0_f64;
    for k in 0..d {
        let cols: Vec<Vec<f64>> = chains
            .iter()
            .map(|ch| ch.iter().map(|draw| draw[k]).collect())
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let ess = bulk_tail_ess(&refs).ess_bulk;
        let rhat = rank_split_rhat(&refs).value;
        if ess.is_finite() {
            min_ess = min_ess.min(ess);
        }
        if rhat.is_finite() {
            worst_rhat = worst_rhat.max(rhat);
        }
    }
    (min_ess, worst_rhat)
}

pub struct TargetGradEval<'a, T: Target + ?Sized>(pub &'a T);

impl<T: Target + ?Sized> DensityEvaluator for TargetGradEval<'_, T> {
    fn dim(&self) -> usize {
        self.0.dim()
    }

    fn log_density(&mut self, q: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let lp = self.0.log_density(q);
        Ok(if lp.is_finite() {
            EvalOutcome::Finite(lp)
        } else {
            EvalOutcome::OutsideSupport
        })
    }
}

impl<T: Target + ?Sized> GradEvaluator for TargetGradEval<'_, T> {
    fn log_density_grad(
        &mut self,
        q: &[f64],
        grad: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let lp = self.0.log_density_grad(q, grad);
        Ok(if lp.is_finite() && grad.iter().all(|g| g.is_finite()) {
            EvalOutcome::Finite(lp)
        } else {
            EvalOutcome::OutsideSupport
        })
    }
}

/// Standard Neal's funnel: `v = x[0] ~ N(0, 3^2)`, `x[1..] | v ~ N(0, exp(v))`.
#[allow(clippy::cast_precision_loss)]
pub fn neals_funnel(d: usize) -> impl Target {
    let n_children = (d - 1) as f64;
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let v = x[0];
            if !v.is_finite() || v.abs() > 40.0 {
                return f64::NEG_INFINITY;
            }
            let inv_var = (-v).exp();
            let sum_sq: f64 = x[1..].iter().map(|&xi| xi * xi).sum();
            -0.5 * v * v / 9.0 - 0.5 * n_children * v - 0.5 * sum_sq * inv_var
        },
        move |x: &[f64], g: &mut [f64]| {
            let v = x[0];
            if !v.is_finite() || v.abs() > 40.0 {
                g.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let inv_var = (-v).exp();
            let mut sum_sq = 0.0_f64;
            for j in 1..d {
                sum_sq += x[j] * x[j];
                g[j] = -x[j] * inv_var;
            }
            g[0] = -v / 9.0 - 0.5 * n_children + 0.5 * sum_sq * inv_var;
            -0.5 * v * v / 9.0 - 0.5 * n_children * v - 0.5 * sum_sq * inv_var
        },
    )
}
