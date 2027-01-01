//! Paper 11 post-warmup prefix-survival straggler telemetry.
//!
//! Requires an explicit `planned_steps_per_unit >= 1` so prefix survival is always
//! measured against the declared step budget rather than an implicit maximum.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Error returned when straggler telemetry inputs are invalid.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum StragglerError {
    /// `planned_steps_per_unit` must be explicitly specified and `>= 1`.
    #[error("planned_steps_per_unit must be >= 1, got 0")]
    ZeroPlannedSteps,
    /// At least one execution unit (chain/batch lane) must be provided.
    #[error("completed_steps_per_unit must be non-empty")]
    EmptyUnits,
}

/// Paper 11 post-warmup prefix-survival telemetry summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StragglerTelemetry {
    /// Explicit planned step budget per unit.
    pub planned_steps_per_unit: usize,
    /// Number of parallel units (chains / speculative lanes).
    pub n_units: usize,
    /// Prefix survival fraction `S(t) = (1/U) * sum_u I(completed_u >= t)` for `t = 1..=planned_steps_per_unit`.
    pub prefix_survival: Vec<f64>,
    /// Mean prefix survival `(1 / T) * sum_{t=1}^T S(t)` (equals `0.5` on half-completed batches).
    pub mean_prefix_survival: f64,
    /// Fraction of units that completed all `planned_steps_per_unit`.
    pub full_completion_rate: f64,
    /// Minimum completed steps across units (clamped to `planned_steps_per_unit`).
    pub min_completed_steps: usize,
    /// Maximum completed steps across units (clamped to `planned_steps_per_unit`).
    pub max_completed_steps: usize,
    /// Straggler efficiency ratio `mean_completed / max_completed` (`1.0` when perfectly balanced).
    pub balance_ratio: f64,
}

/// Compute Paper 11 post-warmup prefix-survival telemetry.
///
/// Each entry in `completed_steps_per_unit` is the number of committed post-warmup steps
/// completed by that unit; values exceeding `planned_steps_per_unit` are clamped to
/// `planned_steps_per_unit` when computing prefix survival.
///
/// # Errors
/// Returns [`StragglerError`] if `planned_steps_per_unit == 0` or `completed_steps_per_unit` is empty.
#[allow(clippy::cast_precision_loss)]
pub fn compute_straggler_telemetry(
    completed_steps_per_unit: &[usize],
    planned_steps_per_unit: usize,
) -> Result<StragglerTelemetry, StragglerError> {
    if planned_steps_per_unit == 0 {
        return Err(StragglerError::ZeroPlannedSteps);
    }
    if completed_steps_per_unit.is_empty() {
        return Err(StragglerError::EmptyUnits);
    }

    let n_units = completed_steps_per_unit.len();
    let n_units_f = n_units as f64;

    let clamped: Vec<usize> = completed_steps_per_unit
        .iter()
        .map(|&s| s.min(planned_steps_per_unit))
        .collect();

    let mut prefix_survival = Vec::with_capacity(planned_steps_per_unit);
    let mut sum_survival = 0.0;
    for t in 1..=planned_steps_per_unit {
        let alive = clamped.iter().filter(|&&c| c >= t).count();
        let frac = (alive as f64) / n_units_f;
        prefix_survival.push(frac);
        sum_survival += frac;
    }

    let mean_prefix_survival = sum_survival / (planned_steps_per_unit as f64);
    let full_completed = clamped
        .iter()
        .filter(|&&c| c == planned_steps_per_unit)
        .count();
    let full_completion_rate = (full_completed as f64) / n_units_f;

    let min_completed_steps = clamped.iter().copied().min().unwrap_or(0);
    let max_completed_steps = clamped.iter().copied().max().unwrap_or(0);
    let mean_completed = (clamped.iter().sum::<usize>() as f64) / n_units_f;
    let balance_ratio = if max_completed_steps == 0 {
        1.0
    } else {
        mean_completed / (max_completed_steps as f64)
    };

    Ok(StragglerTelemetry {
        planned_steps_per_unit,
        n_units,
        prefix_survival,
        mean_prefix_survival,
        full_completion_rate,
        min_completed_steps,
        max_completed_steps,
        balance_ratio,
    })
}
