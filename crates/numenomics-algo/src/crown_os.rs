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
use numenomics_core::special::log_sum_exp;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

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

/// Estimate local slope `a_k` at the midpoint of `[lower, upper]` via central finite differences,
/// reusing `mid` scratch buffer across cells.
fn estimate_cell_slope(
    target: &dyn IntervalBoundTarget,
    lower: &[f64],
    upper: &[f64],
    mid: &mut [f64],
) -> Vec<f64> {
    let d = lower.len();
    for j in 0..d {
        mid[j] = f64::midpoint(lower[j], upper[j]);
    }
    let mut slope = vec![0.0; d];

    for j in 0..d {
        let width = upper[j] - lower[j];
        let h = (width * 0.25).min(1e-4);
        if h <= 0.0 || !h.is_finite() {
            continue;
        }
        let orig = mid[j];
        mid[j] = (orig + h).min(upper[j]);
        let f_plus = eval_point_log_target(target, mid);
        let x_plus = mid[j];
        mid[j] = (orig - h).max(lower[j]);
        let f_minus = eval_point_log_target(target, mid);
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

/// Precomputed per-cell, per-axis parameters for fast box-truncated tilted inverse-CDF sampling.
#[derive(Clone, Copy, Debug)]
struct TiltedAxisPrecomp {
    lo: f64,
    hi: f64,
    slope: f64,
    w: f64,
    aw: f64,
    inv_a: f64,
    /// `exp(-aw)` when `slope > 0.0`, `exp_m1(aw)` when `slope < 0.0`, unused when `small_tilt`.
    exp_factor: f64,
    small_tilt: bool,
}

impl TiltedAxisPrecomp {
    #[inline]
    fn new(lo: f64, hi: f64, a: f64) -> Self {
        let w = hi - lo;
        let aw = a * w;
        let small_tilt = aw.abs() < 1e-7;
        let (inv_a, exp_factor) = if small_tilt {
            (0.0, 0.0)
        } else if a > 0.0 {
            (1.0 / a, (-aw).exp())
        } else {
            (1.0 / a, aw.exp_m1())
        };
        Self {
            lo,
            hi,
            slope: a,
            w,
            aw,
            inv_a,
            exp_factor,
            small_tilt,
        }
    }

    /// Sample `X ~ density proportional to exp(a * x)` on `[lo, hi]` using precomputed inverse CDF.
    #[inline]
    #[must_use]
    fn sample(self, u: f64) -> f64 {
        if self.small_tilt {
            // Small-tilt Taylor inverse CDF: x = lo + w * (u + 0.5 * aw * u * (1 - u))
            let frac = (u + 0.5 * self.aw * u * (1.0 - u)).clamp(0.0, 1.0);
            return (self.lo + frac * self.w).clamp(self.lo, self.hi);
        }
        let x = if self.slope > 0.0 {
            // x = hi + (1/a) * ln(u + (1 - u) * exp(-a * w))
            let inner = (1.0 - u).mul_add(self.exp_factor, u);
            self.hi + inner.ln() * self.inv_a
        } else {
            // a < 0: x = lo + (1/a) * ln(1 + u * expm1(a * w))
            let inner = 1.0 + u * self.exp_factor;
            self.lo + inner.ln() * self.inv_a
        };
        x.clamp(self.lo, self.hi)
    }
}

/// Construct a sound [`BspCellState`] with outward-rounded mass bounds matching `CrownOsVerifier`.
fn build_cell_state(
    target: &dyn IntervalBoundTarget,
    lower: Vec<f64>,
    upper: Vec<f64>,
    transcendental_env: f64,
    use_tilted: bool,
    mid_scratch: &mut [f64],
) -> Result<BspCellState, OracleError> {
    let dim = lower.len();
    let slope = if use_tilted {
        estimate_cell_slope(target, &lower, &upper, mid_scratch)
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

/// Evaluate a single exact rejection-sampling proposal indexed by `proposal_idx`
/// into caller-owned scratch buffer `x_buf` (zero heap allocations per proposal).
///
/// Returns `true` if accepted (leaving the accepted draw in `x_buf`), or `false` if rejected.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_rejection_proposal_into(
    target: &dyn IntervalBoundTarget,
    intercepts: &[f64],
    axes_flat: &[TiltedAxisPrecomp],
    cdf: &[f64],
    dim: usize,
    seed: u64,
    proposal_idx: usize,
    x_buf: &mut [f64],
) -> bool {
    let mut rng = Substream::new(seed, PhaseDomain::Production, 0, proposal_idx as u64);

    let u_cell = rng.uniform_f64();
    let cell_idx = cdf
        .partition_point(|&p| p < u_cell)
        .min(intercepts.len().saturating_sub(1));

    let axes = &axes_flat[cell_idx * dim..(cell_idx + 1) * dim];
    let mut linear_env = intercepts[cell_idx];
    for (x_slot, ax) in x_buf.iter_mut().zip(axes.iter()) {
        let u_j = rng.uniform_f64();
        let xj = ax.sample(u_j);
        *x_slot = xj;
        linear_env += ax.slope * xj;
    }

    let Some(log_p) = eval_point_log_target(target, x_buf) else {
        return false;
    };
    let log_alpha = (log_p - linear_env).min(0.0);
    let u_acc = rng.uniform_f64();
    u_acc.ln() <= log_alpha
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

    let mut mid_scratch = vec![0.0; dim];
    let root_cell = build_cell_state(
        spec.target.as_ref(),
        spec.domain_lower.clone(),
        spec.domain_upper.clone(),
        config.transcendental_error_envelope,
        config.use_tilted_envelopes,
        &mut mid_scratch,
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

        // Build child states directly in-thread: each ~300 ns evaluation is far below
        // Rayon join overhead, keeping the BSP refinement fast and bit-identical.
        let left_cell = build_cell_state(
            spec.target.as_ref(),
            left_lo,
            left_hi,
            config.transcendental_error_envelope,
            config.use_tilted_envelopes,
            &mut mid_scratch,
        )?;
        let right_cell = build_cell_state(
            spec.target.as_ref(),
            right_lo,
            right_hi,
            config.transcendental_error_envelope,
            config.use_tilted_envelopes,
            &mut mid_scratch,
        )?;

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

        let mut intercepts = Vec::with_capacity(cells.len());
        let mut axes_flat = Vec::with_capacity(cells.len() * dim);
        for c in &cells {
            intercepts.push(c.linear_intercept);
            for j in 0..dim {
                axes_flat.push(TiltedAxisPrecomp::new(
                    c.lower[j],
                    c.upper[j],
                    c.linear_slope[j],
                ));
            }
        }

        accepted_samples = Vec::with_capacity(config.n_exact_samples * dim);
        let mut local_x = vec![0.0_f64; dim];

        #[cfg(feature = "parallel")]
        {
            const PAR_THRESHOLD: usize = 512;
            const CHUNK_SIZE: usize = 256;

            while n_accepted < config.n_exact_samples
                && n_proposals < config.max_rejection_proposals
            {
                let remaining_needed = config.n_exact_samples - n_accepted;
                let remaining_budget = config.max_rejection_proposals - n_proposals;

                // Adaptive batch size from prior cell-mass ratio (wave 1) or empirical acceptance
                // rate (wave 2+), clamped to avoid excessive overshoot while minimizing Rayon waves.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let est_props = if n_proposals == 0 {
                    let rate_est = if total_lo > 0.0 && log_total_mass.is_finite() {
                        (total_lo / log_total_mass.exp()).clamp(0.15, 1.0)
                    } else {
                        0.5
                    };
                    (((remaining_needed as f64) * 1.05 / rate_est).ceil() as usize)
                        .max(remaining_needed)
                        .min(remaining_needed.saturating_mul(8).max(4096))
                } else {
                    let est_rate = ((n_accepted as f64) + 1.0) / ((n_proposals as f64) + 2.0);
                    (((remaining_needed as f64) * 1.15 / est_rate).ceil() as usize)
                        .max(remaining_needed)
                        .min(65_536)
                };
                let batch_len = est_props.min(remaining_budget);

                if batch_len < PAR_THRESHOLD {
                    for _ in 0..batch_len {
                        let prop_idx = n_proposals;
                        n_proposals += 1;
                        if eval_rejection_proposal_into(
                            spec.target.as_ref(),
                            &intercepts,
                            &axes_flat,
                            &cdf,
                            dim,
                            config.seed,
                            prop_idx,
                            &mut local_x,
                        ) {
                            accepted_samples.extend_from_slice(&local_x);
                            n_accepted += 1;
                            if n_accepted == config.n_exact_samples {
                                break;
                            }
                        }
                    }
                    continue;
                }

                let batch_start = n_proposals;
                let n_chunks = batch_len.div_ceil(CHUNK_SIZE);
                let chunk_results: Vec<(usize, Vec<f64>, Vec<u16>)> = (0..n_chunks)
                    .into_par_iter()
                    .map_init(
                        || vec![0.0_f64; dim],
                        |worker_x, chunk_idx| {
                            let rel_start = chunk_idx * CHUNK_SIZE;
                            let len = (batch_len - rel_start).min(CHUNK_SIZE);
                            let mut chunk_samples = Vec::new();
                            let mut chunk_rel_idx = Vec::new();
                            for rel in 0..len {
                                if eval_rejection_proposal_into(
                                    spec.target.as_ref(),
                                    &intercepts,
                                    &axes_flat,
                                    &cdf,
                                    dim,
                                    config.seed,
                                    batch_start + rel_start + rel,
                                    worker_x,
                                ) {
                                    chunk_samples.extend_from_slice(worker_x);
                                    #[allow(clippy::cast_possible_truncation)]
                                    chunk_rel_idx.push(rel as u16);
                                }
                            }
                            (len, chunk_samples, chunk_rel_idx)
                        },
                    )
                    .collect();

                for (len, chunk_samples, chunk_rel_idx) in chunk_results {
                    let needed = config.n_exact_samples - n_accepted;
                    if chunk_rel_idx.len() < needed {
                        accepted_samples.extend_from_slice(&chunk_samples);
                        n_accepted += chunk_rel_idx.len();
                        n_proposals += len;
                    } else {
                        let last_rel = usize::from(chunk_rel_idx[needed - 1]);
                        accepted_samples.extend_from_slice(&chunk_samples[..needed * dim]);
                        n_accepted += needed;
                        n_proposals += last_rel + 1;
                        break;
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
                if eval_rejection_proposal_into(
                    spec.target.as_ref(),
                    &intercepts,
                    &axes_flat,
                    &cdf,
                    dim,
                    config.seed,
                    prop_idx,
                    &mut local_x,
                ) {
                    accepted_samples.extend_from_slice(&local_x);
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
