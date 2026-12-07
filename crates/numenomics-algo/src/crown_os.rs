//! Paper 05: CROWN-OS\* Piecewise-Tilted Exact Sampling & Certified Evidence.
//!
//! Performs adaptive guillotine axis-aligned Binary Space Partition (BSP) refinement over a
//! bounded domain box `\Omega` for any [`IntervalBoundTarget`], computes sound linear
//! upper-bound envelopes `o(x) <= a_k^T x + c_k` on each disjoint cell, builds a genuine
//! [`CrownOsProofArtifact`], verifies it through [`numenomics_core::cert::verify_to_guarantee`]
//! to mint a sealed [`GuaranteeLevel::Certified`] certificate, and draws exact i.i.d.
//! box-truncated tilted-proposal rejection samples using `Philox-4x32-10`.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

use core::cmp::Reverse;
use std::collections::BinaryHeap;

use numenomics_core::cert::{
    CrownOsCell, CrownOsProofArtifact, CrownOsTargetSpec, CrownOsVerifier, GuaranteeLevel,
    Interval, IntervalBoundTarget, ProofInputs, ProofKind, UnverifiedProofArtifact,
    VerificationTarget, verify_to_guarantee,
};
use numenomics_core::oracle::OracleError;
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision};
use numenomics_core::result::{
    CertificateDiagnostics, InferenceResult, ResultPayload, RunProvenance,
};
use numenomics_core::rng::{PhaseDomain, RNG_SPEC_ID, Substream};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::log_sum_exp;

/// Configuration for CROWN-OS\* adaptive BSP certification and exact rejection sampling.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrownOsConfig {
    /// Maximum number of disjoint BSP cells in the partition (must be `>= 1`).
    pub max_cells: usize,
    /// Early-stopping threshold on relative evidence gap `(upper - lower) / upper`.
    pub target_relative_gap: f64,
    /// Number of exact i.i.d. accepted draws to collect from the bounded domain.
    pub n_exact_samples: usize,
    /// Hard cap on total rejection proposals before returning partial draws.
    pub max_rejection_proposals: usize,
    /// Non-negative outward transcendental error envelope added per cell in the proof artifact.
    pub transcendental_error_envelope: f64,
    /// Whether to use local-slope tilted envelopes `a_k^T x + c_k` (vs. zero-slope box ceilings).
    pub use_tilted_envelopes: bool,
    /// Root seed for `Philox-4x32-10`.
    pub seed: u64,
    /// Probed execution device recorded in provenance.
    pub device: ExecutionDevice,
}

impl Default for CrownOsConfig {
    fn default() -> Self {
        Self {
            max_cells: 128,
            target_relative_gap: 1e-3,
            n_exact_samples: 512,
            max_rejection_proposals: 200_000,
            transcendental_error_envelope: 1e-12,
            use_tilted_envelopes: true,
            seed: 42,
            device: ExecutionDevice::cpu(),
        }
    }
}

/// Complete output of Paper 05 CROWN-OS\*: certified evidence result + exact i.i.d. draws.
#[derive(Clone, Debug, PartialEq)]
pub struct CrownOsRunOutput {
    /// Canonical `InferenceResult` carrying `ResultPayload::CertifiedBound` and
    /// `GuaranteeLevel::Certified(VerifiedCertificate)` (when verification succeeds).
    pub evidence_result: InferenceResult,
    /// Replayable unverified proof artifact passed to `CrownOsVerifier`.
    pub proof_artifact: UnverifiedProofArtifact,
    /// Exact accepted samples in row-major `[n_accepted, dim]` layout.
    pub accepted_samples: Vec<f64>,
    /// Number of accepted i.i.d. draws (`accepted_samples.len() == n_accepted * dim`).
    pub n_accepted: usize,
    /// Ambient parameter dimension `d`.
    pub dim: usize,
    /// Total rejection proposals evaluated.
    pub n_proposals: usize,
    /// Empirical rejection acceptance rate `n_accepted / n_proposals`.
    pub acceptance_rate: f64,
    /// Final number of disjoint BSP cells.
    pub n_cells: usize,
}

/// Total-ordered wrapper around non-negative cell mass gap for deterministic `BinaryHeap` ordering.
#[derive(Clone, Copy, Debug)]
struct OrderedGap(f64);

impl PartialEq for OrderedGap {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for OrderedGap {}

impl PartialOrd for OrderedGap {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedGap {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

#[derive(Clone, Debug)]
struct BspCellState {
    lower: Vec<f64>,
    upper: Vec<f64>,
    linear_slope: Vec<f64>,
    linear_intercept: f64,
    mass_lo: f64,
    mass_hi: f64,
    log_tilted_mass: f64,
}

/// Evaluate exact `log_target(x)` at a point `x` via `IntervalBoundTarget::eval_log_density_point`.
///
/// Never approximates `log_target(x)` using the midpoint of an interval enclosure.
fn eval_point_log_target(target: &dyn IntervalBoundTarget, x: &[f64]) -> Option<f64> {
    let v = target.eval_log_density_point(x)?;
    if v.is_finite() { Some(v) } else { None }
}

/// Estimate local slope `a_k` at the midpoint of `[lower, upper]` via central finite differences.
fn estimate_cell_slope(target: &dyn IntervalBoundTarget, lower: &[f64], upper: &[f64]) -> Vec<f64> {
    let d = lower.len();
    let mut mid: Vec<f64> = (0..d).map(|j| f64::midpoint(lower[j], upper[j])).collect();
    let mut slope = vec![0.0; d];

    for j in 0..d {
        let width = upper[j] - lower[j];
        let h = (width * 0.25).min(1e-4);
        if h <= 0.0 || !h.is_finite() {
            continue;
        }
        let orig = mid[j];
        mid[j] = (orig + h).min(upper[j]);
        let f_plus = eval_point_log_target(target, &mid);
        let x_plus = mid[j];
        mid[j] = (orig - h).max(lower[j]);
        let f_minus = eval_point_log_target(target, &mid);
        let x_minus = mid[j];
        mid[j] = orig;

        if let (Some(fp), Some(fm)) = (f_plus, f_minus) {
            let dx = x_plus - x_minus;
            if dx > 0.0 {
                let g = (fp - fm) / dx;
                if g.is_finite() {
                    slope[j] = g;
                }
            }
        }
    }
    slope
}

/// Compute exact log integral `ln(int_lo^hi exp(a * x) dx)` in a numerically stable way.
#[must_use]
fn log_tilted_1d_integral(lo: f64, hi: f64, a: f64) -> f64 {
    let w = hi - lo;
    if w <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let aw = a * w;
    if aw.abs() < 1e-7 {
        let mid = f64::midpoint(lo, hi);
        let half = 0.5 * aw;
        // sinh(z)/z = 1 + z^2/6 + z^4/120
        let series = 1.0 + (half * half) / 6.0 + (half * half * half * half) / 120.0;
        a * mid + w.ln() + series.ln()
    } else if a > 0.0 {
        // exp(a * hi) * (1 - exp(-a * w)) / a
        a * hi + (-(-aw).exp_m1()).ln() - a.ln()
    } else {
        // exp(a * lo) * (1 - exp(a * w)) / (-a)
        a * lo + (-(aw).exp_m1()).ln() - (-a).ln()
    }
}

/// Sample `X ~ density proportional to exp(a * x)` on `[lo, hi]` using inverse CDF.
#[must_use]
fn sample_tilted_1d(lo: f64, hi: f64, a: f64, u: f64) -> f64 {
    let w = hi - lo;
    let aw = a * w;
    if aw.abs() < 1e-7 {
        // Small-tilt Taylor inverse CDF: x = lo + w * (u + 0.5 * aw * u * (1 - u))
        let frac = (u + 0.5 * aw * u * (1.0 - u)).clamp(0.0, 1.0);
        return (lo + frac * w).clamp(lo, hi);
    }
    let x = if a > 0.0 {
        // x = hi + (1/a) * ln(u + (1 - u) * exp(-a * w))
        let inner = (1.0 - u).mul_add((-aw).exp(), u);
        hi + inner.ln() / a
    } else {
        // a < 0: x = lo + (1/a) * ln(1 - u * (1 - exp(a * w)))
        let inner = 1.0 + u * aw.exp_m1();
        lo + inner.ln() / a
    };
    x.clamp(lo, hi)
}

/// Construct a sound [`BspCellState`] with outward-rounded mass bounds matching `CrownOsVerifier`.
fn build_cell_state(
    target: &dyn IntervalBoundTarget,
    lower: Vec<f64>,
    upper: Vec<f64>,
    transcendental_env: f64,
    use_tilted: bool,
) -> Result<BspCellState, OracleError> {
    let dim = lower.len();
    let slope = if use_tilted {
        estimate_cell_slope(target, &lower, &upper)
    } else {
        vec![0.0; dim]
    };

    // Obtain a sound upper bound on sup_{x in cell} (log_target(x) - slope^T x).
    let raw_intercept = target
        .log_target_minus_affine_upper(&lower, &upper, &slope, 0.0)
        .ok_or_else(|| OracleError::NonFiniteOutput {
            detail: "IntervalBoundTarget returned non-finite affine upper bound".to_owned(),
        })?;
    let mut intercept = raw_intercept.next_up().next_up();

    // Guarantee `log_target_minus_affine_upper(cell, slope, intercept) <= 0.0` under outward rounding.
    for _ in 0..8 {
        let check = target
            .log_target_minus_affine_upper(&lower, &upper, &slope, intercept)
            .ok_or_else(|| OracleError::NonFiniteOutput {
                detail: "IntervalBoundTarget returned non-finite residual check".to_owned(),
            })?;
        if check <= 0.0 {
            break;
        }
        intercept = (intercept + check).next_up().next_up();
    }

    // Replicate `CrownOsVerifier`'s log-space outward-rounded cell mass bounds so claimed bounds
    // match and avoid linear-space `exp(lin_max) * volume` overflow.
    let mut log_vol = Interval::point(0.0);
    let mut lin_max = Interval::point(intercept);
    let mut log_tilted_mass = intercept;
    for j in 0..dim {
        let lo = lower[j];
        let hi = upper[j];
        let a = slope[j];
        let width = Interval::point(hi).sub(Interval::point(lo));
        let log_w = Interval {
            lo: Interval::ln_lower(width.lo),
            hi: Interval::ln_upper(width.hi),
        };
        log_vol = Interval {
            lo: if log_vol.lo.is_finite() && log_w.lo.is_finite() {
                (log_vol.lo + log_w.lo).next_down()
            } else {
                f64::NEG_INFINITY
            },
            hi: (log_vol.hi + log_w.hi).next_up(),
        };
        let corner = if a >= 0.0 { hi } else { lo };
        lin_max = lin_max.add(Interval::point(a).mul(Interval::point(corner)));
        log_tilted_mass += log_tilted_1d_integral(lo, hi, a);
    }

    let log_iv =
        target
            .log_target_interval(&lower, &upper)
            .ok_or_else(|| OracleError::NonFiniteOutput {
                detail: "IntervalBoundTarget returned non-finite log_target_interval".to_owned(),
            })?;
    let log_mass_lo = if log_vol.lo.is_finite() {
        (log_iv.lo + log_vol.lo).next_down()
    } else {
        f64::NEG_INFINITY
    };
    let mass_lo = (Interval::exp_lower(log_mass_lo) - transcendental_env)
        .next_down()
        .next_down()
        .max(0.0);

    let log_mass_hi = (lin_max.hi + log_vol.hi).next_up();
    let mass_hi = (Interval::exp_upper(log_mass_hi) + transcendental_env)
        .next_up()
        .next_up();

    if !mass_lo.is_finite() || !mass_hi.is_finite() || !log_tilted_mass.is_finite() {
        return Err(OracleError::NonFiniteOutput {
            detail: "CROWN-OS* cell mass bounds overflowed to non-finite".to_owned(),
        });
    }

    Ok(BspCellState {
        lower,
        upper,
        linear_slope: slope,
        linear_intercept: intercept,
        mass_lo,
        mass_hi,
        log_tilted_mass,
    })
}

/// Evaluate a single exact rejection-sampling proposal indexed by `proposal_idx`.
///
/// Returns `Some(x)` if accepted, or `None` if rejected or outside target support.
fn eval_rejection_proposal(
    target: &dyn IntervalBoundTarget,
    cells: &[BspCellState],
    cdf: &[f64],
    dim: usize,
    seed: u64,
    proposal_idx: usize,
) -> Option<Vec<f64>> {
    let mut rng = Substream::new(seed, PhaseDomain::Production, 0, proposal_idx as u64);

    let u_cell = rng.uniform_f64();
    let cell_idx = cdf
        .partition_point(|&p| p < u_cell)
        .min(cells.len().saturating_sub(1));
    let cell = &cells[cell_idx];

    let mut x_buf = vec![0.0; dim];
    let mut linear_env = cell.linear_intercept;
    for (j, x_slot) in x_buf.iter_mut().enumerate().take(dim) {
        let u_j = rng.uniform_f64();
        let xj = sample_tilted_1d(cell.lower[j], cell.upper[j], cell.linear_slope[j], u_j);
        *x_slot = xj;
        linear_env += cell.linear_slope[j] * xj;
    }

    let log_p = eval_point_log_target(target, &x_buf)?;
    let log_alpha = (log_p - linear_env).min(0.0);
    let u_acc = rng.uniform_f64();
    if u_acc.ln() <= log_alpha {
        Some(x_buf)
    } else {
        None
    }
}

/// Execute Paper 05 CROWN-OS\*: adaptive guillotine BSP refinement, independent certification via
/// [`CrownOsVerifier`], and exact box-truncated tilted-proposal i.i.d. rejection sampling.
///
/// # Errors
/// Returns [`OracleError`] if domain bounds, configuration, or target interval evaluations are invalid.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_crown_os(
    spec: &CrownOsTargetSpec,
    config: &CrownOsConfig,
) -> Result<CrownOsRunOutput, OracleError> {
    let dim = spec.domain_lower.len();
    if dim == 0 || spec.domain_upper.len() != dim || spec.target.dim() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: spec.target.dim(),
            actual: dim,
        });
    }
    if config.max_cells == 0 {
        return Err(OracleError::DomainError {
            message: "CrownOsConfig::max_cells must be >= 1".to_owned(),
        });
    }
    if !config.transcendental_error_envelope.is_finite()
        || config.transcendental_error_envelope < 0.0
    {
        return Err(OracleError::DomainError {
            message: "transcendental_error_envelope must be finite and >= 0".to_owned(),
        });
    }
    for j in 0..dim {
        let lo = spec.domain_lower[j];
        let hi = spec.domain_upper[j];
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Err(OracleError::DomainError {
                message: format!("invalid domain box along axis {j}: [{lo}, {hi}]"),
            });
        }
    }

    let exterior_tail = spec
        .target
        .exterior_tail_upper_bound(&spec.domain_lower, &spec.domain_upper)
        .ok_or_else(|| OracleError::NonFiniteOutput {
            detail: "target did not supply a finite exterior tail upper bound".to_owned(),
        })?;
    if !exterior_tail.is_finite() || exterior_tail < 0.0 {
        return Err(OracleError::DomainError {
            message: format!("invalid exterior_tail_upper_bound: {exterior_tail}"),
        });
    }

    let root_cell = build_cell_state(
        spec.target.as_ref(),
        spec.domain_lower.clone(),
        spec.domain_upper.clone(),
        config.transcendental_error_envelope,
        config.use_tilted_envelopes,
    )?;
    let mut total_lo = root_cell.mass_lo;
    let mut total_hi = exterior_tail + root_cell.mass_hi;
    let mut heap = BinaryHeap::with_capacity(config.max_cells);
    heap.push((
        OrderedGap((root_cell.mass_hi - root_cell.mass_lo).max(0.0)),
        Reverse(0_usize),
    ));
    let mut cells = Vec::with_capacity(config.max_cells);
    cells.push(root_cell);

    // Adaptive guillotine BSP refinement: always split the cell with largest (mass_hi - mass_lo)
    // (breaking ties deterministically by smallest cell index) along the coordinate maximizing
    // slope-weighted width `(hi - lo) * (1 + |slope_j|)`.
    while cells.len() < config.max_cells {
        if total_hi > 0.0 && (total_hi - total_lo) / total_hi <= config.target_relative_gap {
            break;
        }
        let Some((OrderedGap(worst_gap), Reverse(worst_idx))) = heap.pop() else {
            break;
        };
        if worst_gap <= 0.0 {
            break;
        }

        let parent = &cells[worst_idx];
        let mut split_axis = 0_usize;
        let mut best_score = -1.0_f64;
        for j in 0..dim {
            let width = parent.upper[j] - parent.lower[j];
            let score = width * (1.0 + parent.linear_slope[j].abs());
            if score > best_score {
                best_score = score;
                split_axis = j;
            }
        }
        let mid = f64::midpoint(parent.lower[split_axis], parent.upper[split_axis]);
        if !(mid > parent.lower[split_axis] && mid < parent.upper[split_axis]) {
            break;
        }

        let mut left_hi = parent.upper.clone();
        left_hi[split_axis] = mid;
        let mut right_lo = parent.lower.clone();
        right_lo[split_axis] = mid;

        let left_lo = parent.lower.clone();
        let right_hi = parent.upper.clone();

        #[cfg(feature = "parallel")]
        let (left_cell, right_cell) = {
            let (left_res, right_res) = rayon::join(
                || {
                    build_cell_state(
                        spec.target.as_ref(),
                        left_lo,
                        left_hi,
                        config.transcendental_error_envelope,
                        config.use_tilted_envelopes,
                    )
                },
                || {
                    build_cell_state(
                        spec.target.as_ref(),
                        right_lo,
                        right_hi,
                        config.transcendental_error_envelope,
                        config.use_tilted_envelopes,
                    )
                },
            );
            (left_res?, right_res?)
        };

        #[cfg(not(feature = "parallel"))]
        let (left_cell, right_cell) = (
            build_cell_state(
                spec.target.as_ref(),
                left_lo,
                left_hi,
                config.transcendental_error_envelope,
                config.use_tilted_envelopes,
            )?,
            build_cell_state(
                spec.target.as_ref(),
                right_lo,
                right_hi,
                config.transcendental_error_envelope,
                config.use_tilted_envelopes,
            )?,
        );

        total_lo =
            (total_lo - cells[worst_idx].mass_lo + left_cell.mass_lo + right_cell.mass_lo).max(0.0);
        total_hi = (total_hi - cells[worst_idx].mass_hi + left_cell.mass_hi + right_cell.mass_hi)
            .max(exterior_tail);

        let left_gap = (left_cell.mass_hi - left_cell.mass_lo).max(0.0);
        let right_gap = (right_cell.mass_hi - right_cell.mass_lo).max(0.0);
        cells[worst_idx] = left_cell;
        let right_idx = cells.len();
        cells.push(right_cell);
        heap.push((OrderedGap(left_gap), Reverse(worst_idx)));
        heap.push((OrderedGap(right_gap), Reverse(right_idx)));
    }

    // Build CrownOsProofArtifact with outward-rounded totals.
    let mut total_lo = 0.0_f64;
    let mut total_hi = 0.0_f64;
    let mut proof_cells = Vec::with_capacity(cells.len());
    for c in &cells {
        total_lo = (total_lo + c.mass_lo).next_down().max(0.0);
        total_hi = (total_hi + c.mass_hi).next_up();
        proof_cells.push(CrownOsCell {
            lower: c.lower.clone(),
            upper: c.upper.clone(),
            linear_slope: c.linear_slope.clone(),
            linear_intercept: c.linear_intercept,
            claimed_cell_mass_upper: c.mass_hi,
        });
    }
    let claimed_lower = total_lo.next_down().max(0.0);
    let claimed_upper = (total_hi + exterior_tail).next_up().next_up();

    let proof_artifact = UnverifiedProofArtifact {
        target_digest: spec.target.target_digest(),
        claimed_lower,
        claimed_upper,
        proof_kind: ProofKind::CrownOs,
        proof_inputs: ProofInputs::CrownOs(CrownOsProofArtifact {
            domain_lower: spec.domain_lower.clone(),
            domain_upper: spec.domain_upper.clone(),
            cells: proof_cells,
            exterior_tail_ceiling: exterior_tail,
            transcendental_error_envelope: config.transcendental_error_envelope,
        }),
    };

    // Independently verify via Layer 0 CrownOsVerifier to mint sealed GuaranteeLevel::Certified.
    let guarantee = verify_to_guarantee(&proof_artifact, &VerificationTarget::CrownOs(spec));

    let (bound_lo, bound_hi, verifier_id, residual_margin) = match &guarantee {
        GuaranteeLevel::Certified(cert) => (
            cert.verified_lower(),
            cert.verified_upper(),
            cert.verifier_id().to_owned(),
            cert.residual_margin(),
        ),
        GuaranteeLevel::Uncertified { .. }
        | GuaranteeLevel::Empirical
        | GuaranteeLevel::ExactReplay => (
            claimed_lower,
            claimed_upper,
            "unverified".to_owned(),
            (claimed_upper - claimed_lower).max(0.0),
        ),
    };

    // Exact box-truncated tilted-proposal i.i.d. rejection sampling using Philox-4x32-10.
    // ONLY execute exact rejection sampling if CrownOsVerifier minted GuaranteeLevel::Certified!
    let mut accepted_samples = Vec::new();
    let mut n_accepted = 0_usize;
    let mut n_proposals = 0_usize;

    if matches!(guarantee, GuaranteeLevel::Certified(_)) && config.n_exact_samples > 0 {
        let log_masses: Vec<f64> = cells.iter().map(|c| c.log_tilted_mass).collect();
        let log_total_mass = log_sum_exp(&log_masses);
        let mut cdf = Vec::with_capacity(cells.len());
        let mut running = 0.0_f64;
        for &lm in &log_masses {
            running += (lm - log_total_mass).exp();
            cdf.push(running);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }

        accepted_samples = Vec::with_capacity(config.n_exact_samples * dim);

        #[cfg(feature = "parallel")]
        {
            while n_accepted < config.n_exact_samples
                && n_proposals < config.max_rejection_proposals
            {
                let remaining_needed = config.n_exact_samples - n_accepted;
                let remaining_budget = config.max_rejection_proposals - n_proposals;
                let batch_len = remaining_needed.min(remaining_budget);
                let batch_start = n_proposals;

                let batch_results: Vec<Option<Vec<f64>>> = (0..batch_len)
                    .into_par_iter()
                    .map(|offset| {
                        eval_rejection_proposal(
                            spec.target.as_ref(),
                            &cells,
                            &cdf,
                            dim,
                            config.seed,
                            batch_start + offset,
                        )
                    })
                    .collect();

                for res in batch_results {
                    n_proposals += 1;
                    if let Some(sample) = res {
                        accepted_samples.extend_from_slice(&sample);
                        n_accepted += 1;
                        if n_accepted == config.n_exact_samples {
                            break;
                        }
                    }
                }
            }
        }

        #[cfg(not(feature = "parallel"))]
        {
            while n_accepted < config.n_exact_samples
                && n_proposals < config.max_rejection_proposals
            {
                let prop_idx = n_proposals;
                n_proposals += 1;
                if let Some(sample) = eval_rejection_proposal(
                    spec.target.as_ref(),
                    &cells,
                    &cdf,
                    dim,
                    config.seed,
                    prop_idx,
                ) {
                    accepted_samples.extend_from_slice(&sample);
                    n_accepted += 1;
                }
            }
        }
    }

    let acceptance_rate = if n_proposals > 0 {
        (n_accepted as f64) / (n_proposals as f64)
    } else {
        0.0
    };

    let provenance = RunProvenance {
        method_name: "CROWN-OS*".to_owned(),
        oracle_name: format!("IntervalBoundTarget(dim={dim})"),
        device_profile: config.device.profile,
        execution_precision: ExecutionPrecision::Fp64,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: config.seed,
        gil_bound: false,
        notes: vec![
            format!("n_cells={}", cells.len()),
            format!("use_tilted={}", config.use_tilted_envelopes),
            format!("verifier={}", CrownOsVerifier::VERIFIER_ID),
            format!("n_accepted={n_accepted}/{n_proposals}"),
        ],
    };

    let evidence_result = InferenceResult::new(
        provenance,
        guarantee,
        ResultPayload::CertifiedBound {
            lower: bound_lo,
            upper: bound_hi,
            diagnostics: CertificateDiagnostics {
                verifier_id,
                residual_margin,
                coverage_ratio: 1.0,
            },
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    Ok(CrownOsRunOutput {
        evidence_result,
        proof_artifact,
        accepted_samples,
        n_accepted,
        dim,
        n_proposals,
        acceptance_rate,
        n_cells: cells.len(),
    })
}
