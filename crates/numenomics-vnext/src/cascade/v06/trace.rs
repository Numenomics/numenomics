//! Optional in-process trace of a Cascade v0.6 run, for debugging and profiling.
//!
//! A run with `V06RunConfig::trace` set reports to a [`TraceSink`], in order: the scouting and
//! routing decision, and for every warmup stage each chain's step size, moves, divergences and
//! evaluations next to the metric in force, plus the raw warmup histories.
//!
//! Tracing never evaluates the target or draws random numbers, so a traced run returns the
//! same draws. Without a sink, an event costs one `Option` check. This crate does no I/O;
//! `numenomics-worker --trace DIR` provides a sink that writes files.

use core::fmt;
use std::sync::Arc;

use numenomics_algo::nuts::{LowRankDiagMetric, PooledChainState};
use serde_json::{Value, json};

/// Receives the trace of a run. Called from the coordinating thread only.
pub trait TraceSink: Send + Sync {
    /// One event with its JSON payload.
    fn event(&self, name: &str, data: Value);

    /// Paired positions and gradients that chain `chain` saw during warmup `stage`, in the
    /// coordinates being sampled.
    fn history(&self, stage: &str, chain: usize, positions: &[Vec<f64>], grads: &[Vec<f64>]);
}

/// Shared handle to a [`TraceSink`]. Two handles are equal if they share the sink.
#[derive(Clone)]
pub struct Trace(Arc<dyn TraceSink>);

impl Trace {
    /// Report to `sink`.
    pub fn new(sink: impl TraceSink + 'static) -> Self {
        Self(Arc::new(sink))
    }
}

impl fmt::Debug for Trace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Trace(..)")
    }
}

impl PartialEq for Trace {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Record `fields()` as event `name`. `fields` only runs when tracing.
pub(crate) fn event(trace: Option<&Trace>, name: &str, fields: impl FnOnce() -> Value) {
    if let Some(t) = trace {
        t.0.event(name, fields());
    }
}

/// Record the state of all chains at the end of warmup `stage`, which ran under `metric` and
/// took `(transitions, evaluations)` per chain, plus their histories.
pub(crate) fn stage(
    trace: Option<&Trace>,
    stage: &str,
    states: &[PooledChainState],
    metric: &LowRankDiagMetric,
    cost: &[(usize, u64)],
) {
    let Some(t) = trace else { return };
    event(trace, stage, || {
        let diag = metric.inv_mass_diag();
        let chains: Vec<Value> = states
            .iter()
            .zip(cost)
            .map(|(s, (transitions, evals))| {
                json!({
                    "eps": s.eps,
                    "lp": s.lp,
                    "moves": s.window_moves,
                    "late_divergences": s.late_warmup_divergences,
                    "transitions": transitions,
                    "evals": evals,
                })
            })
            .collect();
        json!({
            "metric": {
                "dense": metric.has_dense(),
                "rank": metric.rank(),
                "blocks": metric.num_blocks(),
                "log_det": metric.log_det_inv_mass(),
                "diag_min": diag.iter().copied().fold(f64::INFINITY, f64::min),
                "diag_max": diag.iter().copied().fold(0.0, f64::max),
            },
            "chains": chains,
        })
    });
    for (chain, s) in states.iter().enumerate() {
        let (positions, grads) = s.adapter_histories();
        t.0.history(stage, chain, positions, grads);
    }
}
