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

/// Compute Paper 11 post-warmup prefix-survival telemetry in `O(T + U)` time via histogram +
/// reverse suffix sum (proven bit-exact to `O(T * U)` filtering in Pudding
/// `Cascade.Certificates.DiagnosticsIdentities.straggler_suffix_sum_card`).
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

    // Single O(U) pass: clamp, build exact histogram, and accumulate min/max/sum.
    let mut hist = vec![0_usize; planned_steps_per_unit + 1];
    let mut min_completed_steps = usize::MAX;
    let mut max_completed_steps = 0_usize;
    let mut sum_completed: usize = 0;
    for &s in completed_steps_per_unit {
        let c = s.min(planned_steps_per_unit);
        hist[c] += 1;
        min_completed_steps = min_completed_steps.min(c);
        max_completed_steps = max_completed_steps.max(c);
        sum_completed += c;
    }

    // Reverse O(T) suffix sum: alive(t) = alive(t + 1) + hist[t].
    let mut prefix_survival = vec![0.0; planned_steps_per_unit];
    let mut alive: usize = 0;
    for t in (1..=planned_steps_per_unit).rev() {
        alive += hist[t];
        prefix_survival[t - 1] = (alive as f64) / n_units_f;
    }

    // Accumulate in ascending t = 1..=T order for bit-exact parity with forward summation.
    let sum_survival: f64 = prefix_survival.iter().sum();
    let mean_prefix_survival = sum_survival / (planned_steps_per_unit as f64);
    let full_completion_rate = (hist[planned_steps_per_unit] as f64) / n_units_f;
    let mean_completed = (sum_completed as f64) / n_units_f;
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

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::{PhaseDomain, Substream};

    #[allow(clippy::cast_precision_loss)]
    fn ref_straggler(completed: &[usize], planned: usize) -> StragglerTelemetry {
        let u = completed.len();
        let uf = u as f64;
        let clamped: Vec<usize> = completed.iter().map(|&s| s.min(planned)).collect();
        let mut prefix_survival = Vec::with_capacity(planned);
        let mut sum_survival = 0.0;
        for t in 1..=planned {
            let alive = clamped.iter().filter(|&&c| c >= t).count();
            let frac = (alive as f64) / uf;
            prefix_survival.push(frac);
            sum_survival += frac;
        }
        let mean_prefix_survival = sum_survival / (planned as f64);
        let full_completed = clamped.iter().filter(|&&c| c == planned).count();
        let full_completion_rate = (full_completed as f64) / uf;
        let min_completed_steps = clamped.iter().copied().min().unwrap_or(0);
        let max_completed_steps = clamped.iter().copied().max().unwrap_or(0);
        let mean_completed = (clamped.iter().sum::<usize>() as f64) / uf;
        let balance_ratio = if max_completed_steps == 0 {
            1.0
        } else {
            mean_completed / (max_completed_steps as f64)
        };
        StragglerTelemetry {
            planned_steps_per_unit: planned,
            n_units: u,
            prefix_survival,
            mean_prefix_survival,
            full_completion_rate,
            min_completed_steps,
            max_completed_steps,
            balance_ratio,
        }
    }

    #[test]
    fn histogram_suffix_sum_is_bit_exact_with_reference() {
        let mut rng = Substream::new(1111, PhaseDomain::Production, 3, 0);
        let cases: Vec<(Vec<usize>, usize)> = vec![
            (vec![0, 0, 0, 0], 10),
            (vec![10, 10, 10], 10),
            (vec![0, 1, 5, 10, 15, 999], 10),
            (vec![3], 1),
            (
                (0..512).map(|_| (rng.next_u32() as usize) % 600).collect(),
                500,
            ),
        ];

        for (completed, planned) in cases {
            let got = compute_straggler_telemetry(&completed, planned).unwrap();
            let want = ref_straggler(&completed, planned);
            assert_eq!(got.planned_steps_per_unit, want.planned_steps_per_unit);
            assert_eq!(got.n_units, want.n_units);
            assert_eq!(got.min_completed_steps, want.min_completed_steps);
            assert_eq!(got.max_completed_steps, want.max_completed_steps);
            assert_eq!(
                got.mean_prefix_survival.to_bits(),
                want.mean_prefix_survival.to_bits()
            );
            assert_eq!(
                got.full_completion_rate.to_bits(),
                want.full_completion_rate.to_bits()
            );
            assert_eq!(got.balance_ratio.to_bits(), want.balance_ratio.to_bits());
            assert_eq!(got.prefix_survival.len(), want.prefix_survival.len());
            for (g, w) in got.prefix_survival.iter().zip(want.prefix_survival.iter()) {
                assert_eq!(g.to_bits(), w.to_bits());
            }
        }
    }
}
