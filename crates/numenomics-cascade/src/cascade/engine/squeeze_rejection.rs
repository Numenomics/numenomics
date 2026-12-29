//! Lean-backed 1D collapsed-core exact `TV = 0` piecewise squeeze rejection and certified
//! zero-slack `[log Z_lb, log Z_ub]` evidence enclosures.
//!
//! # Formal Lean 4 Coverage vs. Numerically Verified Extensions
//! - **Formally proven in `Numenomics/pudding#153`–`#154`:**
//!   - `Cascade.Transforms.SqueezeRejection` (`pudding#153`): generic piecewise squeeze
//!     rejection (`TV = 0` and linear/log evidence bounds) for any certified disjoint
//!     partition with `L_k <= exp(ell(x)) <= exp(U_k)`, `L_term = 0`, and a **single shared
//!     uniform variate `u`** across fast squeeze acceptance (`u * hi <= lo`) and full
//!     evaluation (`u * hi <= f(x)`).
//!   - `Cascade.Transforms.CollapsedCore` (`pudding#153`) &
//!     `Cascade.Transforms.CollapsedCoreEvidence` (`pudding#154`): exact monotone-split
//!     endpoint envelopes `ell(u) = rising(t(u)) + falling(t(u))` on `u in [0, pi/2)` under
//!     `tau = s * tan(u)`, exact `evidenceLogConst(J, p) = log(2/pi) + (1/2) log p - (J/2) log(2 pi)`,
//!     zero-slack `[log Z_lb, log Z_ub]` enclosures, `enclosure_width_bound`, and
//!     `enclosure_refinement_monotone` for **`HalfCauchy` scale prior + single observation per
//!     group + marginalized conjugate Gaussian common location `mu`**.
//! - **Numerically verified extensions (same outward-rounded monotone-split construction,
//!   outside the current Lean theorem statements):**
//!   - Additional positive scale priors: `HalfNormal`, `HalfStudentT(df >= 1)`, `Exponential`.
//!   - Multi-observation group sufficient statistics (`count >= 2`) with outward-rounded FP64
//!     accumulation enclosures.
//!   - Fixed-`mu` 1D collapsed cores (`mu_prior = None`).
//!
//! # Portability
//! Zero `unsafe_code`, strictly deterministic `Philox-4x32-10` substreams with dedicated
//! disjoint [`StreamTag`] domains (serial == parallel bit-identical, zero stream overlap across
//! up to `2^48` draws per chain), and `--no-default-features` WASM-clean.

use core::f64::consts::{FRAC_PI_2, LN_2, PI, TAU};
use std::collections::BinaryHeap;

use numenomics_core::rng::PhaseDomain;
use numenomics_core::special::{HALF_LN_2PI, lgamma};
use numenomics_ir::graph::{BinOp, FactorGraph, FactorKind, LocalTape, TNode, UnOp};
use numenomics_ir::interval::{
    SPECIAL_ABS_SLACK, SPECIAL_ULPS, TRANSCENDENTAL_ULPS, next_down_n, next_up_n,
};
use numenomics_ir::quadrature::integrate_adaptive;
use numenomics_ir::schema::{SupportConstraint, VarType};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

use crate::par::par_map;
use crate::sampling::{self, StreamTag};

/// Default bin count for certified 1D collapsed-core squeeze rejection envelopes.
///
/// Adaptive bisection with 512 bins takes ~0.1 ms, reaches >99.5% squeeze acceptance rate
/// (evaluating `ell` on <0.5% of trials), and produces tight zero-slack `[log Z_lb, log Z_ub]`.
pub const DEFAULT_SQUEEZE_BINS: usize = 512;

/// Generous safety ceiling on rejection trials per single accepted draw so an uncertified
/// pathological target can never loop indefinitely.
const MAX_TRIALS_PER_DRAW: u64 = 1_000_000;

/// Strict FP64 outward-rounded bounds on `pi`, `2*pi`, and `pi/2`.
///
/// In IEEE-754 `f64`, `PI < exact pi < PI.next_up()` and
/// `FRAC_PI_2 < exact pi/2 < FRAC_PI_2.next_up()`. Taking `next_down`/`next_up`
/// brackets each mathematical constant strictly on both sides.
const PI_DN: f64 = PI.next_down();
const PI_UP: f64 = PI.next_up();
const TAU_DN: f64 = TAU.next_down();
const TAU_UP: f64 = TAU.next_up();
const PI_HALF_DN: f64 = FRAC_PI_2.next_down();
const PI_HALF_UP: f64 = FRAC_PI_2.next_up();

// ---------------------------------------------------------------------------
// Outward-rounded FP64 arithmetic primitives (zero unsafe, WASM-clean)
// ---------------------------------------------------------------------------

#[inline]
fn add_dn(a: f64, b: f64) -> f64 {
    (a + b).next_down()
}

#[inline]
fn add_up(a: f64, b: f64) -> f64 {
    (a + b).next_up()
}

#[inline]
fn sub_dn(a: f64, b: f64) -> f64 {
    (a - b).next_down()
}

#[inline]
fn sub_up(a: f64, b: f64) -> f64 {
    (a - b).next_up()
}

/// Outward-down product of two non-negative finite reals (`a >= 0, b >= 0`).
#[inline]
fn mul_dn_nn(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        (a * b).next_down().max(0.0)
    }
}

/// Outward-up product of two non-negative finite reals (`a >= 0, b >= 0`).
#[inline]
fn mul_up_nn(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        (a * b).next_up()
    }
}

/// Outward-down quotient `a / b` for `a >= 0, b > 0`.
#[inline]
fn div_dn_pos(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        0.0
    } else {
        (a / b).next_down().max(0.0)
    }
}

/// Outward-up quotient `a / b` for `a >= 0, b > 0`.
#[inline]
fn div_up_pos(a: f64, b: f64) -> f64 {
    if a == 0.0 { 0.0 } else { (a / b).next_up() }
}

#[inline]
fn ln_dn(x: f64) -> f64 {
    next_down_n(x.ln(), TRANSCENDENTAL_ULPS)
}

#[inline]
fn ln_up(x: f64) -> f64 {
    next_up_n(x.ln(), TRANSCENDENTAL_ULPS)
}

#[inline]
fn ln1p_dn(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        next_down_n(x.ln_1p(), TRANSCENDENTAL_ULPS)
    }
}

#[inline]
fn ln1p_up(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        next_up_n(x.ln_1p(), TRANSCENDENTAL_ULPS)
    }
}

#[inline]
fn exp_dn(x: f64) -> f64 {
    next_down_n(x.exp(), TRANSCENDENTAL_ULPS).max(0.0)
}

#[inline]
fn exp_up(x: f64) -> f64 {
    next_up_n(x.exp(), TRANSCENDENTAL_ULPS)
}

#[inline]
fn tan_dn(u: f64) -> f64 {
    if u == 0.0 {
        0.0
    } else {
        next_down_n(u.tan(), TRANSCENDENTAL_ULPS).max(0.0)
    }
}

#[inline]
fn tan_up(u: f64) -> f64 {
    if u == 0.0 {
        0.0
    } else {
        next_up_n(u.tan(), TRANSCENDENTAL_ULPS)
    }
}

#[inline]
fn lgamma_dn(x: f64) -> f64 {
    next_down_n(lgamma(x), SPECIAL_ULPS) - SPECIAL_ABS_SLACK
}

#[inline]
fn lgamma_up(x: f64) -> f64 {
    next_up_n(lgamma(x), SPECIAL_ULPS) + SPECIAL_ABS_SLACK
}

/// Outward-rounded square `[lo, hi]` of a real known to lie in `[a_dn, a_up]`.
#[inline]
fn sq_bounds(a_dn: f64, a_up: f64) -> (f64, f64) {
    if a_dn >= 0.0 {
        (mul_dn_nn(a_dn, a_dn), mul_up_nn(a_up, a_up))
    } else if a_up <= 0.0 {
        let lo_abs = -a_up;
        let hi_abs = -a_dn;
        (mul_dn_nn(lo_abs, lo_abs), mul_up_nn(hi_abs, hi_abs))
    } else {
        let max_abs = (-a_dn).max(a_up);
        (0.0, mul_up_nn(max_abs, max_abs))
    }
}

/// Outward-rounded product `[lo, hi]` of `w in [w_dn, w_up]` (`w_dn >= 0`) and `x in [x_dn, x_up]`.
#[inline]
fn mul_nonneg_signed(w_dn: f64, w_up: f64, x_dn: f64, x_up: f64) -> (f64, f64) {
    let lo = if x_dn >= 0.0 {
        mul_dn_nn(w_dn, x_dn)
    } else {
        -mul_up_nn(w_up, -x_dn)
    };
    let hi = if x_up >= 0.0 {
        mul_up_nn(w_up, x_up)
    } else {
        -mul_dn_nn(w_dn, -x_up)
    };
    (lo, hi)
}

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

/// Fail-closed validation and runtime certification errors for 1D squeeze rejection.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum SqueezeError {
    /// Partition is empty or has fewer than 2 bins where a terminal bin is required.
    #[error("invalid squeeze partition: {reason}")]
    InvalidPartition {
        /// Human-readable reason.
        reason: String,
    },
    /// Bins are not strictly disjoint and contiguous across `[domain_lo, domain_hi)`.
    #[error("non-disjoint or gapped bin coverage at bin {bin}: {detail}")]
    NonContiguousBins {
        /// Offending bin index.
        bin: usize,
        /// Detailed diagnostic.
        detail: String,
    },
    /// Outward-rounded bounds violate `0 <= lo <= hi`, finiteness, or terminal `lo == 0`.
    #[error("invalid outward-rounded bounds at bin {bin}: {detail}")]
    InvalidBounds {
        /// Offending bin index.
        bin: usize,
        /// Detailed diagnostic.
        detail: String,
    },
    /// Unbounded or non-integrable tail (envelope mass is non-finite or lower mass <= 0).
    #[error("unbounded or non-integrable envelope: {detail}")]
    UnboundedEnvelope {
        /// Detailed diagnostic.
        detail: String,
    },
    /// Invalid structural parameter in a collapsed hierarchical model.
    #[error("invalid collapsed-core model parameter: {detail}")]
    InvalidModel {
        /// Detailed diagnostic.
        detail: String,
    },
    /// Runtime target evaluation returned a non-finite log-density.
    #[error("non-finite target log-density at x={x}: {value}")]
    NonFiniteTarget {
        /// Query point.
        x: f64,
        /// Returned log-density.
        value: f64,
    },
    /// Runtime envelope violation: target fell outside certified `[L_k, U_k]` (fail closed).
    #[error(
        "envelope violation in bin {bin} at x={x}: shifted_ell={shifted_ell}, lower_density={lower_density}, upper_log={upper_log}"
    )]
    EnvelopeViolation {
        /// Bin index where violation occurred.
        bin: usize,
        /// Sampled coordinate.
        x: f64,
        /// Evaluated shifted log-density `ell(x) - shift`.
        shifted_ell: f64,
        /// Bin lower density bound `L_k` (in shifted units).
        lower_density: f64,
        /// Bin upper log-density bound `U_k - shift`.
        upper_log: f64,
    },
    /// Safety cap on rejection trials exceeded (envelope too loose or target misspecified).
    #[error("rejection trial cap ({max_trials}) exceeded while drawing sample")]
    TrialCapExceeded {
        /// Maximum trials permitted per draw.
        max_trials: u64,
    },
    /// High-precision quadrature point estimate fell outside certified `[log Z_lb, log Z_ub]`.
    #[error(
        "quadrature log Z ({quad_log_z}) fell outside certified enclosure [{log_z_lb}, {log_z_ub}]"
    )]
    EnclosureConsistencyFailure {
        /// Quadrature point estimate.
        quad_log_z: f64,
        /// Certified lower bound.
        log_z_lb: f64,
        /// Certified upper bound.
        log_z_ub: f64,
    },
    /// Evaluation budget `max_evals` exhausted during envelope setup, quadrature, or sampling.
    #[error("evaluation budget ({max_evals}) exceeded (used {used_evals})")]
    BudgetExceeded {
        /// Evaluation budget cap.
        max_evals: u64,
        /// Evaluations consumed when budget was exceeded.
        used_evals: u64,
    },
}

// ---------------------------------------------------------------------------
// Generic Lean-backed Piecewise Squeeze Rejection (`SqueezeRejection.lean`)
// ---------------------------------------------------------------------------

/// One disjoint bin `I_k = [lo_x, hi_x)` of a 1D piecewise squeeze rejection envelope.
///
/// Matches `Cascade.Transforms.SqueezeRejection`:
/// - `lower_density` is stored in density units (shifted by `log_shift` when constructed via
///   [`PiecewiseSqueezeEnvelope::from_raw_bins`]), allowing exact `0.0` on terminal open-ended
///   bins (`CollapsedCore.binLower`).
/// - `upper_log_density` is an outward-UP log-density bound `U_k` such that `ell(x) <= U_k`
///   for every `x in [lo_x, hi_x)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawSqueezeBin {
    /// Left endpoint `a_k`.
    pub lo_x: f64,
    /// Right endpoint `b_k` used for sampling (`a_k < b_k`).
    pub hi_x: f64,
    /// Outward-DOWN bin width `w_dn <= exact(b_k - a_k)`.
    pub width_dn: f64,
    /// Outward-UP bin width `w_up >= exact(b_k - a_k)`.
    pub width_up: f64,
    /// Outward-DOWN lower log-density bound on `[lo_x, hi_x)`, or `None` when `L_k = 0`
    /// (mandatory for terminal open-ended bins).
    pub lower_log_density: Option<f64>,
    /// Outward-UP upper log-density bound `U_k` on `[lo_x, hi_x)`.
    pub upper_log_density: f64,
    /// `true` iff this bin covers an open-ended singular boundary (e.g. `[a, pi/2)`),
    /// in which case `lower_log_density` MUST be `None` (`L_k = 0.0`).
    pub is_terminal: bool,
}

/// Internal validated bin stored in shifted density units for overflow/underflow immunity.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ValidatedBin {
    lo_x: f64,
    hi_x: f64,
    width_dn: f64,
    width_up: f64,
    /// Shifted outward-DOWN lower density `L_k >= 0` (`0.0` for terminal bin).
    lower_density: f64,
    /// Shifted outward-UP upper log-density `U_k - shift <= 0`.
    upper_log_shifted: f64,
    /// Shifted outward-UP upper density `hi_k = exp_up(U_k - shift) > 0`.
    upper_density: f64,
    /// Proposal area `(hi_x - lo_x) * upper_density` used for exact bin selection.
    proposal_area: f64,
    is_terminal: bool,
}

/// Lean-certified zero-slack log-evidence enclosure `[log_z_lb, log_z_ub]`
/// (`Cascade.Transforms.CollapsedCoreEvidence`).
///
/// The real-valued Lean 4 proofs establish exact enclosure soundness over ℝ; IEEE-754 FP64
/// directed rounding and `libm` ULP slack assumptions (`TRANSCENDENTAL_ULPS`, `SPECIAL_ULPS`)
/// lie outside the formal real-arithmetic proofs.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CertifiedLogZEnclosure {
    /// Certified outward-rounded lower bound `log Z_lb <= log Z_full` (zero slack).
    pub log_z_lb: f64,
    /// Certified outward-rounded upper bound `log Z_full <= log Z_ub` (zero slack).
    pub log_z_ub: f64,
    /// Exact enclosure width `log_z_ub - log_z_lb >= 0`.
    pub width: f64,
    /// Certified linear-ratio upper bound `(sum w_up (U - L)) / (sum w_dn L)` from
    /// `CollapsedCoreEvidence.enclosure_width_bound`.
    pub gap_bound: f64,
    /// High-precision point estimate `log Z_full` verified to lie strictly inside
    /// `[log_z_lb, log_z_ub]` when available.
    pub log_z_point: Option<f64>,
    /// Number of disjoint bins in the certifying partition.
    pub n_bins: usize,
    /// Lower-to-upper linear mass ratio `(sum w_dn L) / (sum w_up U)` (guaranteed lower bound
    /// on the fast squeeze acceptance probability).
    pub squeeze_mass_ratio: f64,
}

/// Telemetry from exact `TV = 0` piecewise squeeze rejection sampling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SqueezeTelemetry {
    /// Total accepted i.i.d. draws.
    pub n_draws: usize,
    /// Total independent proposal trials executed.
    pub n_trials: u64,
    /// Draws accepted immediately by the fast squeeze test `u * hi_k <= L_k` (0 target evals).
    pub n_squeeze_accepts: u64,
    /// Full target evaluations performed (`ell(x)` calls when `u * hi_k > L_k`).
    pub n_full_evals: u64,
    /// Target/endpoint evaluations spent building the envelope and certifying quadrature `log Z`.
    #[serde(default)]
    pub setup_evals: u64,
    /// Draws accepted after full target evaluation.
    pub n_eval_accepts: u64,
    /// Fraction of trials accepted immediately by squeeze (`n_squeeze_accepts / n_trials`).
    pub squeeze_accept_rate: f64,
    /// Overall per-trial acceptance rate (`n_draws / n_trials`).
    pub total_accept_rate: f64,
    /// Number of bins in the envelope.
    pub n_bins: usize,
}

/// Validated 1D piecewise squeeze rejection envelope (`Cascade.Transforms.SqueezeRejection`).
///
/// Guarantees:
/// - Disjoint contiguous coverage of `[domain_lo, domain_hi)` with zero gaps/overlaps.
/// - Strictly outward-rounded density bounds `0 <= L_k <= exp_up(U_k - shift)` with
///   mandatory `L_term = 0.0` on any terminal bin.
/// - Overflow/underflow-immune log-shift normalization (`shift = max_k U_k`).
/// - Certified zero-slack `[log Z_lb, log Z_ub]` enclosure with `enclosure_width_bound`.
#[derive(Clone, Debug)]
pub struct PiecewiseSqueezeEnvelope {
    bins: Vec<ValidatedBin>,
    /// Cumulative proposal areas for O(log K) exact bin selection.
    cdf: Vec<f64>,
    total_proposal_area: f64,
    /// Additive log shift `max_k U_k` subtracted from `ell(x)` during sampling.
    log_shift: f64,
    /// Certified zero-slack evidence enclosure (including additive normalizing constant `[c_dn, c_up]`).
    enclosure: CertifiedLogZEnclosure,
    /// Total evaluations spent building the envelope and certifying quadrature `log Z`.
    setup_evals: u64,
}

impl PiecewiseSqueezeEnvelope {
    /// Validates raw disjoint bins and builds a shift-stabilized squeeze rejection envelope
    /// together with its certified zero-slack `[log Z_lb, log Z_ub]` enclosure.
    ///
    /// Fails closed on any non-disjoint/gapped bins, non-finite or inverted bounds, non-zero
    /// lower bound on a terminal bin, non-positive total lower mass, or non-finite envelope mass.
    ///
    /// # Errors
    /// Returns [`SqueezeError`] if partition coverage, outward-rounded bounds, terminal zero-lower
    /// invariant, or total enclosure mass fails validation.
    pub fn from_raw_bins(
        raw_bins: &[RawSqueezeBin],
        domain_lo: f64,
        domain_hi: f64,
        log_const_dn: f64,
        log_const_up: f64,
    ) -> Result<Self, SqueezeError> {
        if raw_bins.is_empty() {
            return Err(SqueezeError::InvalidPartition {
                reason: "bin slice is empty".to_owned(),
            });
        }
        if !domain_lo.is_finite() || !domain_hi.is_finite() || !(domain_lo < domain_hi) {
            return Err(SqueezeError::InvalidPartition {
                reason: format!("invalid domain [{domain_lo}, {domain_hi})"),
            });
        }
        if !log_const_dn.is_finite() || !log_const_up.is_finite() || !(log_const_dn <= log_const_up)
        {
            return Err(SqueezeError::InvalidBounds {
                bin: 0,
                detail: format!(
                    "invalid outward log-constant bounds [{log_const_dn}, {log_const_up}]"
                ),
            });
        }

        // 1. Validate disjoint contiguous coverage and find max upper log-density `log_shift`.
        let mut log_shift = f64::NEG_INFINITY;
        for (k, bin) in raw_bins.iter().enumerate() {
            if !bin.lo_x.is_finite() || !bin.hi_x.is_finite() || !(bin.lo_x < bin.hi_x) {
                return Err(SqueezeError::NonContiguousBins {
                    bin: k,
                    detail: format!("invalid bin endpoints [{}, {})", bin.lo_x, bin.hi_x),
                });
            }
            if k == 0 && bin.lo_x != domain_lo {
                return Err(SqueezeError::NonContiguousBins {
                    bin: k,
                    detail: format!("first bin lo_x={} != domain_lo={domain_lo}", bin.lo_x),
                });
            }
            if k > 0 && bin.lo_x != raw_bins[k - 1].hi_x {
                return Err(SqueezeError::NonContiguousBins {
                    bin: k,
                    detail: format!(
                        "gap or overlap: bin[{k}].lo_x={} != bin[{}].hi_x={}",
                        bin.lo_x,
                        k - 1,
                        raw_bins[k - 1].hi_x
                    ),
                });
            }
            if k + 1 == raw_bins.len() && bin.hi_x != domain_hi {
                return Err(SqueezeError::NonContiguousBins {
                    bin: k,
                    detail: format!("last bin hi_x={} != domain_hi={domain_hi}", bin.hi_x),
                });
            }
            if !bin.width_dn.is_finite()
                || !bin.width_up.is_finite()
                || !(bin.width_dn > 0.0)
                || !(bin.width_dn <= bin.width_up)
            {
                return Err(SqueezeError::InvalidBounds {
                    bin: k,
                    detail: format!("invalid width bounds [{}, {}]", bin.width_dn, bin.width_up),
                });
            }
            let sample_w = bin.hi_x - bin.lo_x;
            if !(bin.width_dn <= sample_w && sample_w <= bin.width_up) {
                return Err(SqueezeError::InvalidBounds {
                    bin: k,
                    detail: format!(
                        "sample width {sample_w} outside [{}, {}]",
                        bin.width_dn, bin.width_up
                    ),
                });
            }
            if !bin.upper_log_density.is_finite() {
                return Err(SqueezeError::UnboundedEnvelope {
                    detail: format!(
                        "bin {k} has non-finite upper log-density {}",
                        bin.upper_log_density
                    ),
                });
            }
            if bin.is_terminal && bin.lower_log_density.is_some() {
                return Err(SqueezeError::InvalidBounds {
                    bin: k,
                    detail: "terminal open-ended bin must have zero lower density (None)"
                        .to_owned(),
                });
            }
            if let Some(lo_log) = bin.lower_log_density {
                if !lo_log.is_finite() || !(lo_log <= bin.upper_log_density) {
                    return Err(SqueezeError::InvalidBounds {
                        bin: k,
                        detail: format!(
                            "lower log bound {lo_log} invalid or > upper log bound {}",
                            bin.upper_log_density
                        ),
                    });
                }
            }
            log_shift = log_shift.max(bin.upper_log_density);
        }
        if !log_shift.is_finite() {
            return Err(SqueezeError::UnboundedEnvelope {
                detail: "envelope log_shift is non-finite".to_owned(),
            });
        }

        // 2. Build shift-stabilized validated bins and outward-rounded linear mass sums.
        let mut bins = Vec::with_capacity(raw_bins.len());
        let mut cdf = Vec::with_capacity(raw_bins.len());
        let mut total_proposal_area = 0.0_f64;
        let mut sum_wl_dn = 0.0_f64;
        let mut sum_wu_up = 0.0_f64;
        let mut sum_gap_up = 0.0_f64;

        for (k, bin) in raw_bins.iter().enumerate() {
            let upper_log_shifted = sub_up(bin.upper_log_density, log_shift);
            // Floor tiny underflowing far-tail upper densities (e.g. `HalfNormal` at `exp(-800)`)
            // at `1e-300` (strictly outward-UP >= true `exp(upper_log_shifted)`), preventing
            // subnormal `sample_w * upper_density` underflow while adding < 1e-295 to O(1) mass.
            let upper_density = exp_up(upper_log_shifted).max(1e-300);
            if !upper_density.is_finite() || !(upper_density > 0.0) {
                return Err(SqueezeError::UnboundedEnvelope {
                    detail: format!("bin {k} shifted upper density invalid: {upper_density}"),
                });
            }
            let lower_density = match bin.lower_log_density {
                None => 0.0,
                Some(lo_log) => {
                    let lo_shifted = sub_dn(lo_log, log_shift);
                    exp_dn(lo_shifted)
                }
            };
            if !lower_density.is_finite()
                || !(lower_density >= 0.0)
                || !(lower_density <= upper_density)
            {
                return Err(SqueezeError::InvalidBounds {
                    bin: k,
                    detail: format!(
                        "shifted density bounds invalid: lo={lower_density}, hi={upper_density}"
                    ),
                });
            }

            let sample_w = bin.hi_x - bin.lo_x;
            let proposal_area = sample_w * upper_density;
            if !proposal_area.is_finite() || !(proposal_area > 0.0) {
                return Err(SqueezeError::UnboundedEnvelope {
                    detail: format!("bin {k} proposal area invalid: {proposal_area}"),
                });
            }
            total_proposal_area += proposal_area;
            cdf.push(total_proposal_area);

            let wl_dn = mul_dn_nn(bin.width_dn, lower_density);
            let wu_up = mul_up_nn(bin.width_up, upper_density);
            let diff_up = sub_up(upper_density, lower_density).max(0.0);
            let gap_up = mul_up_nn(bin.width_up, diff_up);

            sum_wl_dn = if sum_wl_dn == 0.0 {
                wl_dn
            } else if wl_dn == 0.0 {
                sum_wl_dn
            } else {
                add_dn(sum_wl_dn, wl_dn).max(0.0)
            };
            sum_wu_up = if sum_wu_up == 0.0 {
                wu_up
            } else {
                add_up(sum_wu_up, wu_up)
            };
            sum_gap_up = if sum_gap_up == 0.0 {
                gap_up
            } else if gap_up == 0.0 {
                sum_gap_up
            } else {
                add_up(sum_gap_up, gap_up)
            };

            bins.push(ValidatedBin {
                lo_x: bin.lo_x,
                hi_x: bin.hi_x,
                width_dn: bin.width_dn,
                width_up: bin.width_up,
                lower_density,
                upper_log_shifted,
                upper_density,
                proposal_area,
                is_terminal: bin.is_terminal,
            });
        }

        if !total_proposal_area.is_finite() || !(total_proposal_area > 0.0) {
            return Err(SqueezeError::UnboundedEnvelope {
                detail: format!("total proposal area invalid: {total_proposal_area}"),
            });
        }
        if !sum_wl_dn.is_finite() || !(sum_wl_dn > 0.0) {
            return Err(SqueezeError::UnboundedEnvelope {
                detail: format!("lower enclosure mass must be strictly positive, got {sum_wl_dn}"),
            });
        }
        if !sum_wu_up.is_finite() || !(sum_wl_dn <= sum_wu_up) {
            return Err(SqueezeError::UnboundedEnvelope {
                detail: format!(
                    "upper enclosure mass invalid: lower={sum_wl_dn}, upper={sum_wu_up}"
                ),
            });
        }

        // Certified zero-slack log-evidence bounds (`CollapsedCoreEvidence.enclosure_sound`).
        let log_z_lb = add_dn(add_dn(ln_dn(sum_wl_dn), log_shift), log_const_dn);
        let log_z_ub = add_up(add_up(ln_up(sum_wu_up), log_shift), log_const_up);
        if !log_z_lb.is_finite() || !log_z_ub.is_finite() || !(log_z_lb <= log_z_ub) {
            return Err(SqueezeError::InvalidBounds {
                bin: 0,
                detail: format!("invalid certified log-Z enclosure [{log_z_lb}, {log_z_ub}]"),
            });
        }

        // Certified gap bound (`CollapsedCoreEvidence.enclosure_width_bound`).
        let gap_bound = div_up_pos(sum_gap_up, sum_wl_dn);
        let squeeze_mass_ratio = (sum_wl_dn / sum_wu_up).clamp(0.0, 1.0);
        let enclosure = CertifiedLogZEnclosure {
            log_z_lb,
            log_z_ub,
            width: (log_z_ub - log_z_lb).max(0.0),
            gap_bound,
            log_z_point: None,
            n_bins: bins.len(),
            squeeze_mass_ratio,
        };

        Ok(Self {
            bins,
            cdf,
            total_proposal_area,
            log_shift,
            enclosure,
            setup_evals: 0,
        })
    }

    /// Evaluations spent constructing this envelope and certifying its quadrature `log Z`.
    #[must_use]
    pub const fn setup_evals(&self) -> u64 {
        self.setup_evals
    }

    /// Number of disjoint bins in this envelope.
    #[must_use]
    pub fn n_bins(&self) -> usize {
        self.bins.len()
    }

    /// Certified zero-slack `[log Z_lb, log Z_ub]` enclosure.
    #[must_use]
    pub const fn enclosure(&self) -> CertifiedLogZEnclosure {
        self.enclosure
    }

    /// Sets and verifies a high-precision point `log Z` estimate inside `[log_z_lb, log_z_ub]`.
    ///
    /// # Errors
    /// Returns [`SqueezeError::EnclosureConsistencyFailure`] if `quad_log_z` is non-finite or
    /// lies outside `[log_z_lb, log_z_ub]`.
    pub fn attach_verified_point_log_z(&mut self, quad_log_z: f64) -> Result<(), SqueezeError> {
        if !quad_log_z.is_finite()
            || quad_log_z < self.enclosure.log_z_lb
            || quad_log_z > self.enclosure.log_z_ub
        {
            return Err(SqueezeError::EnclosureConsistencyFailure {
                quad_log_z,
                log_z_lb: self.enclosure.log_z_lb,
                log_z_ub: self.enclosure.log_z_ub,
            });
        }
        self.enclosure.log_z_point = Some(quad_log_z);
        Ok(())
    }

    /// Select bin `k` proportional to `proposal_area[k]` via exact O(log K) binary search.
    #[inline]
    fn select_bin(&self, u_bin: f64) -> usize {
        let target = u_bin * self.total_proposal_area;
        let idx = self.cdf.partition_point(|&c| c <= target);
        idx.min(self.bins.len() - 1)
    }

    /// Draw ONE exact `TV = 0` sample using the Lean `SqueezeRejection` shared-uniform rule.
    ///
    /// Returns `(x, trials, squeeze_accepted, full_evals)`.
    ///
    /// # Errors
    /// Returns [`SqueezeError::NonFiniteTarget`], [`SqueezeError::EnvelopeViolation`], or
    /// [`SqueezeError::TrialCapExceeded`] if the target fails closed at runtime.
    #[inline]
    pub fn sample_one<F>(
        &self,
        log_density: &F,
        rng: &mut numenomics_core::rng::Substream,
    ) -> Result<(f64, u64, bool, u64), SqueezeError>
    where
        F: Fn(f64) -> f64,
    {
        let mut trials = 0_u64;
        let mut full_evals = 0_u64;
        while trials < MAX_TRIALS_PER_DRAW {
            trials += 1;
            let u_bin = rng.uniform_f64();
            let u_pos = rng.uniform_f64();
            // CRITICAL Lean invariant (`SqueezeRejection.squeeze`):
            // ONE shared uniform variate `u` governs BOTH the squeeze shortcut and the full test!
            let u_shared = rng.uniform_f64();

            let k = self.select_bin(u_bin);
            let bin = &self.bins[k];
            let x = bin.lo_x + u_pos * (bin.hi_x - bin.lo_x);
            let u_hi = u_shared * bin.upper_density;

            // Fast squeeze test: skip `log_density(x)` completely when `u * hi_k <= L_k`.
            if u_hi <= bin.lower_density {
                return Ok((x, trials, true, full_evals));
            }

            // Full evaluation test with the EXACT SAME `u_shared`.
            full_evals += 1;
            let ell = log_density(x);
            if !ell.is_finite() {
                return Err(SqueezeError::NonFiniteTarget { x, value: ell });
            }
            let shifted_ell = ell - self.log_shift;
            // Fail-closed runtime envelope certification check:
            // `shifted_ell` MUST satisfy `L_k <= exp_up(shifted_ell)` and `shifted_ell <= U_k - shift`.
            // A violation indicates an uncertified/corrupted envelope (e.g. sharp uncovered peak).
            if shifted_ell > bin.upper_log_shifted || exp_up(shifted_ell) < bin.lower_density {
                return Err(SqueezeError::EnvelopeViolation {
                    bin: k,
                    x,
                    shifted_ell,
                    lower_density: bin.lower_density,
                    upper_log: bin.upper_log_shifted,
                });
            }
            let target_density = shifted_ell.exp();
            if u_hi <= target_density {
                return Ok((x, trials, false, full_evals));
            }
        }
        Err(SqueezeError::TrialCapExceeded {
            max_trials: MAX_TRIALS_PER_DRAW,
        })
    }

    /// Draw `n_chains x draws_per_chain` independent exact `TV = 0` samples.
    ///
    /// Every `(chain, draw)` uses its own deterministic `Philox-4x32-10` substream under the
    /// dedicated [`StreamTag::SqueezeRejection1D`] domain (disjoint from `StreamTag::BackSample`),
    /// so `parallel == false` and `parallel == true` (and `--no-default-features` WASM) are
    /// bit-for-bit identical with zero stream overlap up to `2^48` draws per chain.
    ///
    /// # Errors
    /// Returns [`SqueezeError`] if any draw encounters a non-finite target, envelope violation,
    /// or trial cap exceedance.
    pub fn sample_chains<F>(
        &self,
        log_density: &F,
        n_chains: usize,
        draws_per_chain: usize,
        seed: u64,
        parallel: bool,
    ) -> Result<(Vec<Vec<f64>>, SqueezeTelemetry), SqueezeError>
    where
        F: Fn(f64) -> f64 + Sync,
    {
        self.sample_chains_budgeted(log_density, n_chains, draws_per_chain, seed, parallel, None)
    }

    /// Budgeted variant of [`Self::sample_chains`] enforcing an optional hard cap
    /// `max_full_evals` on target evaluations during sampling.
    ///
    /// # Errors
    /// Returns [`SqueezeError::BudgetExceeded`] if full target evaluations exceed
    /// `max_full_evals`, or any [`SqueezeError`] from [`Self::sample_one`].
    pub fn sample_chains_budgeted<F>(
        &self,
        log_density: &F,
        n_chains: usize,
        draws_per_chain: usize,
        seed: u64,
        parallel: bool,
        max_full_evals: Option<u64>,
    ) -> Result<(Vec<Vec<f64>>, SqueezeTelemetry), SqueezeError>
    where
        F: Fn(f64) -> f64 + Sync,
    {
        if n_chains == 0 || draws_per_chain == 0 {
            return Ok((
                vec![Vec::new(); n_chains],
                SqueezeTelemetry {
                    setup_evals: self.setup_evals,
                    n_bins: self.bins.len(),
                    ..SqueezeTelemetry::default()
                },
            ));
        }

        let sample_chain = |ci: usize| -> Result<(Vec<f64>, u64, u64, u64, u64), SqueezeError> {
            let mut draws = Vec::with_capacity(draws_per_chain);
            let mut trials = 0_u64;
            let mut sq_acc = 0_u64;
            let mut ev_acc = 0_u64;
            let mut evals = 0_u64;
            for di in 0..draws_per_chain {
                let mut rng = sampling::stream(
                    seed,
                    PhaseDomain::Production,
                    ci as u64,
                    StreamTag::SqueezeRejection1D,
                    di as u64,
                );
                let (x, tr, was_squeeze, fe) = self.sample_one(log_density, &mut rng)?;
                draws.push(x);
                trials += tr;
                evals += fe;
                if let Some(cap) = max_full_evals
                    && evals > cap
                {
                    return Err(SqueezeError::BudgetExceeded {
                        max_evals: cap,
                        used_evals: evals,
                    });
                }
                if was_squeeze {
                    sq_acc += 1;
                } else {
                    ev_acc += 1;
                }
            }
            Ok((draws, trials, sq_acc, ev_acc, evals))
        };

        let results: Vec<Result<(Vec<f64>, u64, u64, u64, u64), SqueezeError>> = if parallel {
            par_map(n_chains, sample_chain)
        } else {
            (0..n_chains).map(sample_chain).collect()
        };

        let mut chains = Vec::with_capacity(n_chains);
        let mut total_trials = 0_u64;
        let mut total_sq_acc = 0_u64;
        let mut total_ev_acc = 0_u64;
        let mut total_evals = 0_u64;
        for res in results {
            let (ch, tr, sq, ev, fe) = res?;
            chains.push(ch);
            total_trials += tr;
            total_sq_acc += sq;
            total_ev_acc += ev;
            total_evals += fe;
        }
        if let Some(cap) = max_full_evals
            && total_evals > cap
        {
            return Err(SqueezeError::BudgetExceeded {
                max_evals: cap,
                used_evals: total_evals,
            });
        }

        let n_draws = n_chains * draws_per_chain;
        let denom = total_trials.max(1) as f64;
        let telemetry = SqueezeTelemetry {
            n_draws,
            n_trials: total_trials,
            n_squeeze_accepts: total_sq_acc,
            n_full_evals: total_evals,
            setup_evals: self.setup_evals,
            n_eval_accepts: total_ev_acc,
            squeeze_accept_rate: (total_sq_acc as f64) / denom,
            total_accept_rate: (n_draws as f64) / denom,
            n_bins: self.bins.len(),
        };
        Ok((chains, telemetry))
    }
}

// ---------------------------------------------------------------------------
// Lean-Backed Hierarchical Collapsed-Core (`CollapsedCore.lean` & `CollapsedCoreEvidence.lean`)
// ---------------------------------------------------------------------------

/// Conjugate Gaussian prior `mu ~ normal(mean, sd)` for a marginalized global location.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaussianLocationPrior {
    /// Prior mean `m_0`.
    pub mean: f64,
    /// Prior standard deviation `s_mu > 0` (prior precision `p = 1 / s_mu^2`).
    pub sd: f64,
}

/// Supported positive 1D scale priors `tau > 0` with tangent-chart monotone split.
///
/// `HalfCauchy` is formally proven in `Numenomics/pudding` (`CollapsedCore.lean` &
/// `CollapsedCoreEvidence.lean`); `HalfNormal`, `HalfStudentT(df >= 1)`, and `Exponential`
/// use the same outward-rounded monotone-split construction and are numerically verified.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ScalePrior1D {
    /// `tau ~ half_cauchy(scale)` (formally proven in `CollapsedCore.lean` / `CollapsedCoreEvidence.lean`).
    HalfCauchy {
        /// Positive scale `s > 0`.
        scale: f64,
    },
    /// `tau ~ half_normal(scale)` (numerically verified outward-rounded extension).
    HalfNormal {
        /// Positive scale `s > 0`.
        scale: f64,
    },
    /// `tau ~ half_student_t(df, scale)` with `df >= 1.0` (numerically verified extension).
    HalfStudentT {
        /// Degrees of freedom `nu >= 1.0`.
        df: f64,
        /// Positive scale `s > 0`.
        scale: f64,
    },
    /// `tau ~ exponential(rate)` (numerically verified extension).
    Exponential {
        /// Positive rate `lambda > 0`.
        rate: f64,
    },
}

impl ScalePrior1D {
    /// Tangent substitution scale `s` (`tau = s * tan(u)` for `u in (0, pi/2)`).
    fn tangent_scale_bounds(self) -> Result<(f64, f64, f64), SqueezeError> {
        match self {
            Self::HalfCauchy { scale } | Self::HalfNormal { scale } => {
                if !scale.is_finite() || !(scale > 0.0) {
                    return Err(SqueezeError::InvalidModel {
                        detail: format!("scale prior requires finite scale > 0, got {scale}"),
                    });
                }
                Ok((scale, scale, scale))
            }
            Self::HalfStudentT { df, scale } => {
                if !df.is_finite() || !(df >= 1.0) || !scale.is_finite() || !(scale > 0.0) {
                    return Err(SqueezeError::InvalidModel {
                        detail: format!(
                            "half_student_t requires df >= 1 and scale > 0, got df={df}, scale={scale}"
                        ),
                    });
                }
                Ok((scale, scale, scale))
            }
            Self::Exponential { rate } => {
                if !rate.is_finite() || !(rate > 0.0) {
                    return Err(SqueezeError::InvalidModel {
                        detail: format!("exponential prior requires finite rate > 0, got {rate}"),
                    });
                }
                let s = 1.0 / rate;
                Ok((div_dn_pos(1.0, rate), s, div_up_pos(1.0, rate)))
            }
        }
    }

    /// Outward-rounded additive log-constant `C_prior` under `tau = s * tan(u)`.
    fn log_const_bounds(self) -> (f64, f64, f64) {
        match self {
            Self::HalfCauchy { .. } => {
                // log(2 / pi)
                let dn = ln_dn(div_dn_pos(2.0, PI_UP));
                let up = ln_up(div_up_pos(2.0, PI_DN));
                let exact = (2.0 / PI).ln();
                (dn, exact, up)
            }
            Self::HalfNormal { .. } => {
                // (1/2) * log(2 / pi)
                let r_dn = ln_dn(div_dn_pos(2.0, PI_UP));
                let r_up = ln_up(div_up_pos(2.0, PI_DN));
                let dn = if r_dn >= 0.0 {
                    mul_dn_nn(0.5, r_dn)
                } else {
                    -mul_up_nn(0.5, -r_dn)
                };
                let up = if r_up >= 0.0 {
                    mul_up_nn(0.5, r_up)
                } else {
                    -mul_dn_nn(0.5, -r_up)
                };
                let exact = 0.5 * (2.0 / PI).ln();
                (dn, exact, up)
            }
            Self::HalfStudentT { df, .. } => {
                // ln(2) + lgamma((nu+1)/2) - lgamma(nu/2) - 0.5 * ln(nu * pi)
                let half_nup1_dn = mul_dn_nn(0.5, add_dn(df, 1.0));
                let half_nup1_up = mul_up_nn(0.5, add_up(df, 1.0));
                let half_nu_dn = mul_dn_nn(0.5, df);
                let half_nu_up = mul_up_nn(0.5, df);
                // lgamma is convex on (0, inf) with minimum near 1.4616; since nu >= 1,
                // half_nup1 >= 1 and half_nu >= 0.5; evaluate at endpoints safely.
                let lg_num_dn = lgamma_dn(half_nup1_dn).min(lgamma_dn(half_nup1_up));
                let lg_num_up = lgamma_up(half_nup1_dn).max(lgamma_up(half_nup1_up));
                let lg_den_dn = lgamma_dn(half_nu_dn).min(lgamma_dn(half_nu_up));
                let lg_den_up = lgamma_up(half_nu_dn).max(lgamma_up(half_nu_up));

                let nu_pi_dn = mul_dn_nn(df, PI_DN);
                let nu_pi_up = mul_up_nn(df, PI_UP);
                let half_ln_nupi_dn = mul_dn_nn(0.5, ln_dn(nu_pi_dn));
                let half_ln_nupi_up = mul_up_nn(0.5, ln_up(nu_pi_up));
                let ln2_dn = ln_dn(2.0);
                let ln2_up = ln_up(2.0);

                let dn = sub_dn(
                    sub_dn(add_dn(ln2_dn, lg_num_dn), lg_den_up),
                    half_ln_nupi_up,
                );
                let up = sub_up(
                    sub_up(add_up(ln2_up, lg_num_up), lg_den_dn),
                    half_ln_nupi_dn,
                );
                let exact =
                    LN_2 + lgamma(0.5 * (df + 1.0)) - lgamma(0.5 * df) - 0.5 * (df * PI).ln();
                (dn, exact, up)
            }
            Self::Exponential { .. } => (0.0, 0.0, 0.0),
        }
    }

    /// Exact prior-ratio term `g(tan(u))` added to `ell(u)` so `exp(ell(u) + C_full)` is the
    /// exact marginal density in `u in (0, pi/2)` under `tau = s * tan(u)`.
    #[inline]
    fn prior_ratio_exact(self, tan_u: f64) -> f64 {
        let tan2 = tan_u * tan_u;
        match self {
            Self::HalfCauchy { .. } => 0.0,
            Self::HalfNormal { .. } => tan2.ln_1p() - 0.5 * tan2,
            Self::HalfStudentT { df, .. } => {
                if df == 1.0 {
                    0.0
                } else {
                    tan2.ln_1p() - 0.5 * (df + 1.0) * (tan2 / df).ln_1p()
                }
            }
            Self::Exponential { .. } => tan2.ln_1p() - tan_u,
        }
    }

    /// Outward-rounded bounds `[g_dn, g_up]` of `prior_ratio` on `[a, b]` (or terminal `[a, pi/2)`).
    ///
    /// Uses exact unimodality (`HalfNormal` & `HalfStudentT(nu >= 1)` peak at `tan(u) = 1`,
    /// `Exponential` is monotonically decreasing everywhere, `HalfCauchy` is identically `0`).
    fn prior_ratio_bin_bounds(
        self,
        tan_a_dn: f64,
        tan_a_up: f64,
        tan_b_dn: Option<f64>,
        tan_b_up: Option<f64>,
    ) -> (Option<f64>, f64) {
        match self {
            Self::HalfCauchy { .. } => (tan_b_dn.map(|_| 0.0), 0.0),
            Self::HalfNormal { .. } => {
                let eval_dn = |x_dn: f64, x_up: f64| {
                    let x2_dn = mul_dn_nn(x_dn, x_dn);
                    let x2_up = mul_up_nn(x_up, x_up);
                    sub_dn(ln1p_dn(x2_dn), mul_up_nn(0.5, x2_up))
                };
                let eval_up = |x_dn: f64, x_up: f64| {
                    let x2_dn = mul_dn_nn(x_dn, x_dn);
                    let x2_up = mul_up_nn(x_up, x_up);
                    sub_up(ln1p_up(x2_up), mul_dn_nn(0.5, x2_dn))
                };
                let peak_up = sub_up(ln_up(2.0), 0.5);
                match (tan_b_dn, tan_b_up) {
                    (Some(tb_dn), Some(tb_up)) => {
                        // Unimodal on [0, inf) with max at x = 1: min is at an endpoint.
                        let lo = eval_dn(tan_a_dn, tan_a_up).min(eval_dn(tb_dn, tb_up));
                        let hi = if tb_up <= 1.0 {
                            eval_up(tb_dn, tb_up)
                        } else if tan_a_dn >= 1.0 {
                            eval_up(tan_a_dn, tan_a_up)
                        } else {
                            peak_up
                        };
                        (Some(lo), hi)
                    }
                    _ => {
                        let hi = if tan_a_dn >= 1.0 {
                            eval_up(tan_a_dn, tan_a_up)
                        } else {
                            peak_up
                        };
                        (None, hi)
                    }
                }
            }
            Self::HalfStudentT { df, .. } => {
                if df == 1.0 {
                    return (tan_b_dn.map(|_| 0.0), 0.0);
                }
                let coef_dn = mul_dn_nn(0.5, add_dn(df, 1.0));
                let coef_up = mul_up_nn(0.5, add_up(df, 1.0));
                let eval_dn = |x_dn: f64, x_up: f64| {
                    let x2_dn = mul_dn_nn(x_dn, x_dn);
                    let x2_up = mul_up_nn(x_up, x_up);
                    sub_dn(
                        ln1p_dn(x2_dn),
                        mul_up_nn(coef_up, ln1p_up(div_up_pos(x2_up, df))),
                    )
                };
                let eval_up = |x_dn: f64, x_up: f64| {
                    let x2_dn = mul_dn_nn(x_dn, x_dn);
                    let x2_up = mul_up_nn(x_up, x_up);
                    sub_up(
                        ln1p_up(x2_up),
                        mul_dn_nn(coef_dn, ln1p_dn(div_dn_pos(x2_dn, df))),
                    )
                };
                let peak_up = sub_up(ln_up(2.0), mul_dn_nn(coef_dn, ln1p_dn(div_dn_pos(1.0, df))));
                match (tan_b_dn, tan_b_up) {
                    (Some(tb_dn), Some(tb_up)) => {
                        let lo = eval_dn(tan_a_dn, tan_a_up).min(eval_dn(tb_dn, tb_up));
                        let hi = if tb_up <= 1.0 {
                            eval_up(tb_dn, tb_up)
                        } else if tan_a_dn >= 1.0 {
                            eval_up(tan_a_dn, tan_a_up)
                        } else {
                            peak_up
                        };
                        (Some(lo), hi)
                    }
                    _ => {
                        let hi = if tan_a_dn >= 1.0 {
                            eval_up(tan_a_dn, tan_a_up)
                        } else {
                            peak_up
                        };
                        (None, hi)
                    }
                }
            }
            Self::Exponential { .. } => {
                // g(x) = ln(1 + x^2) - x is monotonically non-increasing for all x >= 0!
                let hi = sub_up(ln1p_up(mul_up_nn(tan_a_up, tan_a_up)), tan_a_dn);
                match (tan_b_dn, tan_b_up) {
                    (Some(tb_dn), Some(tb_up)) => {
                        let lo = sub_dn(ln1p_dn(mul_dn_nn(tb_dn, tb_dn)), tb_up);
                        (Some(lo), hi)
                    }
                    _ => (None, hi),
                }
            }
        }
    }
}

/// Outward-rounded FP64 interval enclosures for multi-observation group sufficient statistics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroupSuffBounds {
    /// Outward-rounded `[y_bar_dn, y_bar_up]`.
    pub y_bar: (f64, f64),
    /// Outward-rounded `[obs_weight_dn, obs_weight_up]` (`obs_weight_dn > 0`).
    pub obs_weight: (f64, f64),
    /// Outward-rounded `[scatter_dn, scatter_up]` (`scatter_dn >= 0`).
    pub scatter: (f64, f64),
    /// Outward-rounded `[log_scale_dn, log_scale_up]`.
    pub log_scale_sum: (f64, f64),
}

/// Sufficient statistics for one non-empty group in a collapsed hierarchical normal model.
///
/// Covers both single-observation-per-group hierarchies (`count == 1`, `sigma_eff = sigma_g`,
/// `scatter == 0`, zero data-constant rounding overhead — formally proven in
/// `CollapsedCoreEvidence.lean`) and multi-observation groups (`count >= 1`, numerically
/// verified with outward-rounded accumulation enclosures in [`GroupSuffBounds`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CollapsedNormalGroup {
    /// Weighted observation mean `y_bar_g`.
    pub y_bar: f64,
    /// Total observation precision `W_g = sum s_i^-2 > 0`.
    pub obs_weight: f64,
    /// Number of observations `n_g >= 1` in this group.
    pub count: usize,
    /// Within-group weighted scatter `S_g = sum s_i^-2 (y_i - y_bar_g)^2 >= 0`.
    pub scatter: f64,
    /// Sum of log observation scales `D_g = sum ln s_i`.
    pub log_scale_sum: f64,
    /// Exact single-observation scale `sigma_g` when `count == 1 && scatter == 0.0`,
    /// eliminating reciprocal rounding in `sigma_g^2` and keeping `D_g + 0.5 ln W_g == 0` exact.
    pub exact_single_sigma: Option<f64>,
    /// Optional outward-rounded accumulation enclosures for `count >= 2` (when `None` on
    /// `count >= 2`, conservative Higham-style relative error margins are applied outward).
    #[serde(default)]
    pub suff_bounds: Option<GroupSuffBounds>,
}

impl CollapsedNormalGroup {
    /// Construct a single-observation group `(y, sigma)` (e.g. heteroscedastic normal schools).
    #[must_use]
    pub fn single(y: f64, sigma: f64) -> Self {
        Self {
            y_bar: y,
            obs_weight: 1.0 / (sigma * sigma),
            count: 1,
            scatter: 0.0,
            log_scale_sum: sigma.ln(),
            exact_single_sigma: Some(sigma),
            suff_bounds: None,
        }
    }

    /// Construct a multi-observation group directly from `(ys, sigmas)` with rigorous
    /// step-by-step outward-rounded FP64 accumulation bounds.
    ///
    /// # Errors
    /// Returns [`SqueezeError::InvalidModel`] if slices are empty, mismatched, or contain
    /// non-finite / non-positive values.
    pub fn from_observations(ys: &[f64], sigmas: &[f64]) -> Result<Self, SqueezeError> {
        if ys.is_empty() || ys.len() != sigmas.len() {
            return Err(SqueezeError::InvalidModel {
                detail: format!(
                    "from_observations requires non-empty equal slices, got {} and {}",
                    ys.len(),
                    sigmas.len()
                ),
            });
        }
        if ys.len() == 1 {
            if !ys[0].is_finite() || !sigmas[0].is_finite() || !(sigmas[0] > 0.0) {
                return Err(SqueezeError::InvalidModel {
                    detail: "non-finite observation or non-positive sigma".to_owned(),
                });
            }
            return Ok(Self::single(ys[0], sigmas[0]));
        }
        let mut acc = OutwardGroupAcc::default();
        for (&y, &sd) in ys.iter().zip(sigmas) {
            acc.push(y, sd).ok_or_else(|| SqueezeError::InvalidModel {
                detail: format!("invalid observation (y={y}, sd={sd})"),
            })?;
        }
        Ok(acc.into_group())
    }

    /// Resolve outward-rounded `(y_bar_dn, y_bar_up)`, `(w_dn, w_up)`, `(sc_dn, sc_up)`, and
    /// `(ls_dn, ls_up)` enclosing FP64 accumulation rounding.
    fn resolved_bounds(&self) -> Result<GroupSuffBounds, SqueezeError> {
        if let Some(b) = self.suff_bounds {
            if !(b.y_bar.0.is_finite()
                && b.y_bar.1.is_finite()
                && b.y_bar.0 <= b.y_bar.1
                && b.obs_weight.0.is_finite()
                && b.obs_weight.0 > 0.0
                && b.obs_weight.1.is_finite()
                && b.obs_weight.0 <= b.obs_weight.1
                && b.scatter.0.is_finite()
                && b.scatter.0 >= 0.0
                && b.scatter.1.is_finite()
                && b.scatter.0 <= b.scatter.1
                && b.log_scale_sum.0.is_finite()
                && b.log_scale_sum.1.is_finite()
                && b.log_scale_sum.0 <= b.log_scale_sum.1)
            {
                return Err(SqueezeError::InvalidModel {
                    detail: "invalid or non-finite GroupSuffBounds".to_owned(),
                });
            }
            return Ok(b);
        }
        // Fallback for manually constructed multi-observation groups without explicit bounds:
        // apply a conservative Higham-style relative margin `gamma = (8 * count) * eps`.
        if !self.y_bar.is_finite()
            || !self.obs_weight.is_finite()
            || !(self.obs_weight > 0.0)
            || !self.scatter.is_finite()
            || self.scatter < 0.0
            || !self.log_scale_sum.is_finite()
        {
            return Err(SqueezeError::InvalidModel {
                detail: "non-finite or invalid group sufficient statistics".to_owned(),
            });
        }
        if self.count <= 1 {
            return Ok(GroupSuffBounds {
                y_bar: (self.y_bar, self.y_bar),
                obs_weight: (self.obs_weight, self.obs_weight),
                scatter: (self.scatter, self.scatter),
                log_scale_sum: (self.log_scale_sum, self.log_scale_sum),
            });
        }
        let gamma = ((8.0 * (self.count as f64)) * f64::EPSILON).min(0.25);
        let one_m = (1.0 - gamma).next_down().max(0.5);
        let one_p = (1.0 + gamma).next_up();
        let w_dn = mul_dn_nn(self.obs_weight, one_m);
        let w_up = mul_up_nn(self.obs_weight, one_p);
        let sc_dn = mul_dn_nn(self.scatter, one_m);
        let sc_up = mul_up_nn(self.scatter, one_p);
        let ls_rad = mul_up_nn(self.log_scale_sum.abs().max(1.0), gamma);
        let ls_dn = sub_dn(self.log_scale_sum, ls_rad);
        let ls_up = add_up(self.log_scale_sum, ls_rad);
        let spread = (self.scatter / self.obs_weight).sqrt();
        let y_rad = mul_up_nn(self.y_bar.abs().max(spread).max(1.0), gamma);
        let y_dn = sub_dn(self.y_bar, y_rad);
        let y_up = add_up(self.y_bar, y_rad);
        Ok(GroupSuffBounds {
            y_bar: (y_dn, y_up),
            obs_weight: (w_dn, w_up),
            scatter: (sc_dn, sc_up),
            log_scale_sum: (ls_dn, ls_up),
        })
    }

    /// Outward-rounded bounds `[sigma2_dn, sigma2_up]` and point value `sigma2` for `1 / W_g`.
    fn eff_var_bounds(&self, bounds: &GroupSuffBounds) -> Result<(f64, f64, f64), SqueezeError> {
        if let Some(s) = self.exact_single_sigma {
            if !s.is_finite() || !(s > 0.0) {
                return Err(SqueezeError::InvalidModel {
                    detail: format!("group sigma must be finite and > 0, got {s}"),
                });
            }
            let s2 = s * s;
            if !s2.is_finite() || !(s2 > 0.0) {
                return Err(SqueezeError::InvalidModel {
                    detail: format!("group sigma^2 underflowed/overflowed: {s2}"),
                });
            }
            return Ok((mul_dn_nn(s, s), s2, mul_up_nn(s, s)));
        }
        let s2 = 1.0 / self.obs_weight;
        let s2_dn = div_dn_pos(1.0, bounds.obs_weight.1);
        let s2_up = div_up_pos(1.0, bounds.obs_weight.0);
        if !s2.is_finite() || !(s2 > 0.0) || !(s2_dn > 0.0) || !s2_up.is_finite() {
            return Err(SqueezeError::InvalidModel {
                detail: format!("group 1/obs_weight invalid: [{s2_dn}, {s2}, {s2_up}]"),
            });
        }
        Ok((s2_dn, s2, s2_up))
    }

    /// Outward-rounded group sufficient-statistic constant `-(D_g + 0.5 S_g + 0.5 ln W_g)`.
    /// Identically `(0.0, 0.0, 0.0)` for exact single-observation groups (`n_g == 1`).
    fn suff_const_bounds(&self, bounds: &GroupSuffBounds) -> Result<(f64, f64, f64), SqueezeError> {
        if self.count == 0 {
            return Err(SqueezeError::InvalidModel {
                detail: "empty group passed to CollapsedNormalHierarchy".to_owned(),
            });
        }
        if self.exact_single_sigma.is_some() && self.count == 1 && self.scatter == 0.0 {
            return Ok((0.0, 0.0, 0.0));
        }
        let half_s_dn = mul_dn_nn(0.5, bounds.scatter.0);
        let half_s_up = mul_up_nn(0.5, bounds.scatter.1);
        let ln_w_dn = ln_dn(bounds.obs_weight.0);
        let ln_w_up = ln_up(bounds.obs_weight.1);
        let half_ln_w_dn = if ln_w_dn >= 0.0 {
            mul_dn_nn(0.5, ln_w_dn)
        } else {
            -mul_up_nn(0.5, -ln_w_dn)
        };
        let half_ln_w_up = if ln_w_up >= 0.0 {
            mul_up_nn(0.5, ln_w_up)
        } else {
            -mul_dn_nn(0.5, -ln_w_up)
        };
        let sum_dn = add_dn(add_dn(bounds.log_scale_sum.0, half_s_dn), half_ln_w_dn);
        let sum_up = add_up(add_up(bounds.log_scale_sum.1, half_s_up), half_ln_w_up);
        let exact = -(self.log_scale_sum + 0.5 * self.scatter + 0.5 * self.obs_weight.ln());
        if !sum_dn.is_finite() || !sum_up.is_finite() || !exact.is_finite() {
            return Err(SqueezeError::InvalidModel {
                detail: "non-finite group sufficient-statistic constant bounds".to_owned(),
            });
        }
        Ok((-sum_up, exact, -sum_dn))
    }
}

/// Step-by-step outward-rounded West sufficient-statistic accumulator for multi-observation groups.
#[derive(Default)]
struct OutwardGroupAcc {
    count: usize,
    weight: f64,
    anchor: f64,
    offset: f64,
    scatter: f64,
    log_scale: f64,
    single_sd: f64,
    w_dn: f64,
    w_up: f64,
    num_dn: f64,
    num_up: f64,
    sc_dn: f64,
    sc_up: f64,
    ls_dn: f64,
    ls_up: f64,
}

impl OutwardGroupAcc {
    fn push(&mut self, y: f64, sd: f64) -> Option<()> {
        if !y.is_finite() || !sd.is_finite() || !(sd > 0.0) {
            return None;
        }
        let w = 1.0 / (sd * sd);
        let new_w = self.weight + w;
        if !(w > 0.0) || !new_w.is_finite() {
            return None;
        }
        let sd2_dn = mul_dn_nn(sd, sd);
        let sd2_up = mul_up_nn(sd, sd);
        let wi_dn = div_dn_pos(1.0, sd2_up);
        let wi_up = if sd2_dn > 0.0 {
            div_up_pos(1.0, sd2_dn)
        } else {
            return None;
        };
        let lsi_dn = ln_dn(sd);
        let lsi_up = ln_up(sd);

        if self.count == 0 {
            self.anchor = y;
            self.single_sd = sd;
            self.w_dn = wi_dn;
            self.w_up = wi_up;
            self.num_dn = 0.0;
            self.num_up = 0.0;
            self.sc_dn = 0.0;
            self.sc_up = 0.0;
            self.ls_dn = lsi_dn;
            self.ls_up = lsi_up;
        } else {
            self.single_sd = 0.0;
            let off_dn = if self.num_dn >= 0.0 {
                div_dn_pos(self.num_dn, self.w_up)
            } else {
                -div_up_pos(-self.num_dn, self.w_dn)
            };
            let off_up = if self.num_up >= 0.0 {
                div_up_pos(self.num_up, self.w_dn)
            } else {
                -div_dn_pos(-self.num_up, self.w_up)
            };
            let (dy_dn, dy_up) = if y == self.anchor {
                (0.0, 0.0)
            } else {
                (sub_dn(y, self.anchor), sub_up(y, self.anchor))
            };
            let d_dn = sub_dn(dy_dn, off_up);
            let d_up = sub_up(dy_up, off_dn);
            let (d2_dn, d2_up) = sq_bounds(d_dn, d_up);
            let inv_sum_up = add_up(div_up_pos(1.0, self.w_dn), div_up_pos(1.0, wi_dn));
            let inv_sum_dn = add_dn(div_dn_pos(1.0, self.w_up), div_dn_pos(1.0, wi_up)).max(0.0);
            let coef_dn = div_dn_pos(1.0, inv_sum_up);
            let coef_up = if inv_sum_dn > 0.0 {
                div_up_pos(1.0, inv_sum_dn)
            } else {
                return None;
            };
            let inc_dn = mul_dn_nn(coef_dn, d2_dn);
            let inc_up = mul_up_nn(coef_up, d2_up);
            self.sc_dn = if self.sc_dn == 0.0 {
                inc_dn
            } else if inc_dn == 0.0 {
                self.sc_dn
            } else {
                add_dn(self.sc_dn, inc_dn).max(0.0)
            };
            self.sc_up = if self.sc_up == 0.0 {
                inc_up
            } else if inc_up == 0.0 {
                self.sc_up
            } else {
                add_up(self.sc_up, inc_up)
            };
            let (term_dn, term_up) = mul_nonneg_signed(wi_dn, wi_up, dy_dn, dy_up);
            self.num_dn = add_dn(self.num_dn, term_dn);
            self.num_up = add_up(self.num_up, term_up);
            self.w_dn = add_dn(self.w_dn, wi_dn).max(0.0);
            self.w_up = add_up(self.w_up, wi_up);
            self.ls_dn = add_dn(self.ls_dn, lsi_dn);
            self.ls_up = add_up(self.ls_up, lsi_up);
        }

        let delta = (y - self.anchor) - self.offset;
        let frac = w / new_w;
        self.offset += delta * frac;
        self.scatter += self.weight * frac * delta * delta;
        self.weight = new_w;
        self.log_scale += sd.ln();
        self.count += 1;
        Some(())
    }

    fn into_group(self) -> CollapsedNormalGroup {
        let exact_single_sigma = (self.count == 1 && self.scatter == 0.0 && self.single_sd > 0.0)
            .then_some(self.single_sd);
        let suff_bounds = if exact_single_sigma.is_some() {
            None
        } else {
            let off_dn = if self.num_dn >= 0.0 {
                div_dn_pos(self.num_dn, self.w_up)
            } else {
                -div_up_pos(-self.num_dn, self.w_dn)
            };
            let off_up = if self.num_up >= 0.0 {
                div_up_pos(self.num_up, self.w_dn)
            } else {
                -div_dn_pos(-self.num_up, self.w_up)
            };
            Some(GroupSuffBounds {
                y_bar: (add_dn(self.anchor, off_dn), add_up(self.anchor, off_up)),
                obs_weight: (self.w_dn, self.w_up),
                scatter: (self.sc_dn, self.sc_up),
                log_scale_sum: (self.ls_dn, self.ls_up),
            })
        };
        CollapsedNormalGroup {
            y_bar: self.anchor + self.offset,
            obs_weight: self.weight,
            count: self.count,
            scatter: self.scatter,
            log_scale_sum: self.log_scale,
            exact_single_sigma,
            suff_bounds,
        }
    }
}

/// Precomputed outward-rounded group cache for fast monotone-split envelope evaluation.
#[derive(Clone, Copy, Debug)]
struct PreparedGroup {
    dy: f64,
    dy_dn: f64,
    dy_up: f64,
    sigma2: f64,
    sigma2_dn: f64,
    sigma2_up: f64,
}

/// Structurally general hierarchical normal model with a 1D non-Gaussian scale core `tau > 0`
/// and optional analytically marginalized conjugate Gaussian common location `mu`.
///
/// Covers:
/// - 2D `(mu, tau)` -> 1D `u = atan(tau / s)` (`mu_prior: Some(...)`), e.g. centered and
///   non-centered hierarchical normal models after Pass 4 plate elimination.
/// - 1D `(tau,)` -> 1D `u = atan(tau / s)` (`mu_prior: None`, known `fixed_mu`).
#[derive(Clone, Debug)]
pub struct CollapsedNormalHierarchy {
    mu_prior: Option<GaussianLocationPrior>,
    fixed_mu: f64,
    tau_prior: ScalePrior1D,
    /// Tangent scale `s` bounds `(s_dn, s_exact, s_up)`.
    s_dn: f64,
    s_exact: f64,
    s_up: f64,
    /// Prior precision `p = 1 / s_mu^2` bounds when `mu_prior.is_some()`.
    p_dn: f64,
    p_exact: f64,
    p_up: f64,
    /// Precomputed non-empty groups shifted by `m0` (`fixed_mu` or `mu_prior.mean`).
    groups: Vec<PreparedGroup>,
    /// Total observation count `N_obs = sum n_g`.
    total_obs: usize,
    /// Exact additive log-evidence constant bounds `(c_dn, c_exact, c_up)`.
    log_const_dn: f64,
    log_const_exact: f64,
    log_const_up: f64,
}

impl CollapsedNormalHierarchy {
    /// Validates and constructs a [`CollapsedNormalHierarchy`] with exact outward-rounded
    /// `evidenceLogConst` restoration (`CollapsedCoreEvidence.evidenceLogConst`).
    ///
    /// # Errors
    /// Returns [`SqueezeError::InvalidModel`] if any prior hyperparameter or group sufficient
    /// statistic is invalid or non-finite.
    pub fn new(
        mu_prior: Option<GaussianLocationPrior>,
        fixed_mu: f64,
        tau_prior: ScalePrior1D,
        raw_groups: &[CollapsedNormalGroup],
    ) -> Result<Self, SqueezeError> {
        if raw_groups.is_empty() {
            return Err(SqueezeError::InvalidModel {
                detail: "CollapsedNormalHierarchy requires at least one non-empty group".to_owned(),
            });
        }
        let (m0, p_dn, p_exact, p_up) = match mu_prior {
            Some(mp) => {
                if !mp.mean.is_finite() || !mp.sd.is_finite() || !(mp.sd > 0.0) {
                    return Err(SqueezeError::InvalidModel {
                        detail: format!("invalid Gaussian prior on mu: {mp:?}"),
                    });
                }
                let s2_dn = mul_dn_nn(mp.sd, mp.sd);
                let s2_up = mul_up_nn(mp.sd, mp.sd);
                if !(s2_dn > 0.0) || !s2_up.is_finite() {
                    return Err(SqueezeError::InvalidModel {
                        detail: format!("mu prior variance invalid: sd={}", mp.sd),
                    });
                }
                (
                    mp.mean,
                    div_dn_pos(1.0, s2_up),
                    1.0 / (mp.sd * mp.sd),
                    div_up_pos(1.0, s2_dn),
                )
            }
            None => {
                if !fixed_mu.is_finite() {
                    return Err(SqueezeError::InvalidModel {
                        detail: format!("fixed_mu must be finite, got {fixed_mu}"),
                    });
                }
                (fixed_mu, 0.0, 0.0, 0.0)
            }
        };

        let (s_dn, s_exact, s_up) = tau_prior.tangent_scale_bounds()?;

        let mut groups = Vec::with_capacity(raw_groups.len());
        let mut total_obs = 0_usize;
        let mut c_suff_dn = 0.0_f64;
        let mut c_suff_exact = 0.0_f64;
        let mut c_suff_up = 0.0_f64;

        for g in raw_groups {
            let bounds = g.resolved_bounds()?;
            let (sigma2_dn, sigma2, sigma2_up) = g.eff_var_bounds(&bounds)?;
            let (gs_dn, gs_exact, gs_up) = g.suff_const_bounds(&bounds)?;
            total_obs =
                total_obs
                    .checked_add(g.count)
                    .ok_or_else(|| SqueezeError::InvalidModel {
                        detail: "observation count overflow".to_owned(),
                    })?;
            if gs_dn != 0.0 || gs_up != 0.0 {
                c_suff_dn = if c_suff_dn == 0.0 {
                    gs_dn
                } else {
                    add_dn(c_suff_dn, gs_dn)
                };
                c_suff_up = if c_suff_up == 0.0 {
                    gs_up
                } else {
                    add_up(c_suff_up, gs_up)
                };
                c_suff_exact += gs_exact;
            }
            let dy = g.y_bar - m0;
            let (dy_dn, dy_up) = if m0 == 0.0 {
                (bounds.y_bar.0, bounds.y_bar.1)
            } else {
                (sub_dn(bounds.y_bar.0, m0), sub_up(bounds.y_bar.1, m0))
            };
            groups.push(PreparedGroup {
                dy,
                dy_dn,
                dy_up,
                sigma2,
                sigma2_dn,
                sigma2_up,
            });
        }

        // Exact normalizing constant:
        // C_full = C_prior + [0.5 * ln(p) if mu marginalized] - (N_obs / 2) * ln(2*pi) + C_suff
        let (c_prior_dn, c_prior_exact, c_prior_up) = tau_prior.log_const_bounds();

        let (c_mu_dn, c_mu_exact, c_mu_up) = if mu_prior.is_some() {
            let lp_dn = ln_dn(p_dn);
            let lp_up = ln_up(p_up);
            let dn = if lp_dn >= 0.0 {
                mul_dn_nn(0.5, lp_dn)
            } else {
                -mul_up_nn(0.5, -lp_dn)
            };
            let up = if lp_up >= 0.0 {
                mul_up_nn(0.5, lp_up)
            } else {
                -mul_dn_nn(0.5, -lp_up)
            };
            (dn, 0.5 * p_exact.ln(), up)
        } else {
            (0.0, 0.0, 0.0)
        };

        let half_n = 0.5 * (total_obs as f64);
        let ln_tau_dn = ln_dn(TAU_DN);
        let ln_tau_up = ln_up(TAU_UP);
        // -(N_obs / 2) * ln(2*pi)
        let c_obs_dn = -mul_up_nn(half_n, ln_tau_up);
        let c_obs_up = -mul_dn_nn(half_n, ln_tau_dn);
        let c_obs_exact = -(total_obs as f64) * HALF_LN_2PI;

        let log_const_dn = add_dn(add_dn(add_dn(c_prior_dn, c_mu_dn), c_obs_dn), c_suff_dn);
        let log_const_up = add_up(add_up(add_up(c_prior_up, c_mu_up), c_obs_up), c_suff_up);
        let log_const_exact = c_prior_exact + c_mu_exact + c_obs_exact + c_suff_exact;

        if !(log_const_dn.is_finite()
            && log_const_exact.is_finite()
            && log_const_up.is_finite()
            && log_const_dn <= log_const_exact
            && log_const_exact <= log_const_up)
        {
            return Err(SqueezeError::InvalidModel {
                detail: format!(
                    "failed outward constant bounds: [{log_const_dn}, {log_const_exact}, {log_const_up}]"
                ),
            });
        }

        Ok(Self {
            mu_prior,
            fixed_mu: m0,
            tau_prior,
            s_dn,
            s_exact,
            s_up,
            p_dn,
            p_exact,
            p_up,
            groups,
            total_obs,
            log_const_dn,
            log_const_exact,
            log_const_up,
        })
    }

    /// Whether a common Gaussian location `mu` is marginalized analytically.
    #[must_use]
    pub const fn has_marginalized_mu(&self) -> bool {
        self.mu_prior.is_some()
    }

    /// Exact normalizing constant `C_full` restoring `log Z_full` from `log integral exp(ell(u)) du`.
    #[must_use]
    pub const fn evidence_log_const(&self) -> f64 {
        self.log_const_exact
    }

    /// Outward-rounded `[c_dn, c_up]` bounds on `evidence_log_const()`.
    #[must_use]
    pub const fn evidence_log_const_bounds(&self) -> (f64, f64) {
        (self.log_const_dn, self.log_const_up)
    }

    /// Tangent substitution scale `s` (`tau = s * tan(u)`).
    #[must_use]
    pub const fn tangent_scale(&self) -> f64 {
        self.s_exact
    }

    /// Total observation count across all groups.
    #[must_use]
    pub const fn total_obs(&self) -> usize {
        self.total_obs
    }

    /// Exact conditional Gaussian `(mean, sd, precision)` of `mu | tau, y` at variance `t = tau^2`.
    ///
    /// Returns `None` when `mu` is fixed (`has_marginalized_mu() == false`).
    #[must_use]
    pub fn conditional_mu_given_var(&self, t: f64) -> Option<(f64, f64, f64)> {
        self.mu_prior?;
        let mut prec = self.p_exact;
        let mut wy = 0.0_f64;
        for g in &self.groups {
            let w = 1.0 / (g.sigma2 + t);
            prec += w;
            wy += w * g.dy;
        }
        let shift = wy / prec;
        Some((self.fixed_mu + shift, (1.0 / prec).sqrt(), prec))
    }

    /// Evaluates exact `ell(u) = rising(t) + falling(t) + prior_ratio(tan(u))` on `u in (0, pi/2)`.
    #[inline]
    #[must_use]
    pub fn ell(&self, u: f64) -> f64 {
        let tan_u = u.tan();
        let tau = self.s_exact * tan_u;
        let t = tau * tau;
        self.ell_at_var_and_tan(t, tan_u)
    }

    /// Evaluates exact `ell` at given `(t = tau^2, tan_u = tau / s)`.
    #[inline]
    #[must_use]
    pub fn ell_at_var_and_tan(&self, t: f64, tan_u: f64) -> f64 {
        let mut falling_sum = 0.0_f64;
        let rising = if self.mu_prior.is_some() {
            let mut prec = self.p_exact;
            let mut wy = 0.0_f64;
            for g in &self.groups {
                let v = g.sigma2 + t;
                falling_sum += v.ln();
                let w = 1.0 / v;
                prec += w;
                wy += w * g.dy;
            }
            let mode = wy / prec;
            let mut res = self.p_exact * mode * mode;
            for g in &self.groups {
                let d = g.dy - mode;
                res += (d * d) / (g.sigma2 + t);
            }
            -0.5 * prec.ln() - 0.5 * res
        } else {
            let mut quad = 0.0_f64;
            for g in &self.groups {
                let v = g.sigma2 + t;
                falling_sum += v.ln();
                quad += (g.dy * g.dy) / v;
            }
            -0.5 * quad
        };
        let falling = -0.5 * falling_sum;
        rising + falling + self.tau_prior.prior_ratio_exact(tan_u)
    }

    /// Exact full log-density in unconstrained `(mu, log_tau)` space (or `(log_tau,)` if `mu`
    /// is fixed), including the Pass 6 `+ log(tau)` Jacobian.
    ///
    /// Used for exact zero-offset runtime Bayes-identity certification against `ReducedPosterior`
    /// or `FactorGraph` before activating squeeze rejection.
    #[must_use]
    pub fn expected_unconstrained_logp(&self, mu: Option<f64>, log_tau: f64) -> f64 {
        let tau = log_tau.exp();
        let tan_u = tau / self.s_exact;
        let t = tau * tau;
        let ell = self.ell_at_var_and_tan(t, tan_u);
        // Jacobian of tau = s * tan(u): d(tau)/du = s * (1 + tan_u^2).
        let log_jac_u = self.s_exact.ln() + (tan_u * tan_u).ln_1p();
        let log_p_log_tau = ell + self.log_const_exact - log_jac_u + log_tau;
        match (self.conditional_mu_given_var(t), mu) {
            (Some((mean, _sd, prec)), Some(mu_val)) => {
                let d = mu_val - mean;
                let log_cond_mu = -HALF_LN_2PI + 0.5 * prec.ln() - 0.5 * prec * d * d;
                log_p_log_tau + log_cond_mu
            }
            _ => log_p_log_tau,
        }
    }

    // ---- Outward-rounded monotone-split component bounds (`CollapsedCore.lean`) ----

    /// Outward-rounded variance bounds `[t_dn, t_up]` at `u in [0, FRAC_PI_2)`.
    #[inline]
    fn var_bounds(&self, u: f64) -> (f64, f64, f64, f64) {
        let td = tan_dn(u);
        let tu = tan_up(u);
        let sd = mul_dn_nn(self.s_dn, td);
        let su = mul_up_nn(self.s_up, tu);
        (td, tu, mul_dn_nn(sd, sd), mul_up_nn(su, su))
    }

    /// Outward-DOWN bound on `rising(t)` evaluated at `t_dn` (monotone non-decreasing in `t`).
    fn rising_dn_at(&self, t_dn: f64) -> f64 {
        if self.mu_prior.is_some() {
            // Compute approximate mode at `t_dn`; by `CollapsedCore.residual_min`,
            // `residual(t_dn) <= loss(t_dn, m_hat)` holds EXACTLY for ANY real `m_hat`!
            let mut p_approx = self.p_exact;
            let mut wy_approx = 0.0_f64;
            let mut p_up = self.p_up;
            for g in &self.groups {
                let v_dn = add_dn(g.sigma2_dn, t_dn);
                let w_up = div_up_pos(1.0, v_dn);
                p_up = add_up(p_up, w_up);
                let w = 1.0 / (g.sigma2 + t_dn);
                p_approx += w;
                wy_approx += w * g.dy;
            }
            let m_hat = wy_approx / p_approx;
            let (_, m2_up) = sq_bounds(m_hat, m_hat);
            let mut loss_up = mul_up_nn(self.p_up, m2_up);
            for g in &self.groups {
                let v_dn = add_dn(g.sigma2_dn, t_dn);
                let w_up = div_up_pos(1.0, v_dn);
                let d_dn = sub_dn(g.dy_dn, m_hat);
                let d_up = sub_up(g.dy_up, m_hat);
                let (_, d2_up) = sq_bounds(d_dn, d_up);
                let term_up = mul_up_nn(w_up, d2_up);
                loss_up = add_up(loss_up, term_up);
            }
            let ln_p_up = ln_up(p_up);
            let neg_half_ln_p_dn = if ln_p_up >= 0.0 {
                -mul_up_nn(0.5, ln_p_up)
            } else {
                mul_dn_nn(0.5, -ln_p_up)
            };
            sub_dn(neg_half_ln_p_dn, mul_up_nn(0.5, loss_up))
        } else {
            let mut quad_up = 0.0_f64;
            for g in &self.groups {
                let v_dn = add_dn(g.sigma2_dn, t_dn);
                let w_up = div_up_pos(1.0, v_dn);
                let (_, d2_up) = sq_bounds(g.dy_dn, g.dy_up);
                quad_up = add_up(quad_up, mul_up_nn(w_up, d2_up));
            }
            -mul_up_nn(0.5, quad_up)
        }
    }

    /// Outward-UP bound on `rising(t)` evaluated at `t_up` (monotone non-decreasing in `t`).
    ///
    /// Uses the cancellation-free completed-square identity around `m_hat`:
    /// `residual(t) = loss(t, m_hat) - (p * m_hat - sum w_i (dy_i - m_hat))^2 / P(t)`,
    /// guaranteeing `0 <= residual_dn <= residual(t)` with ~10 ULP tightness.
    fn rising_up_at(&self, t_up: f64) -> f64 {
        if self.mu_prior.is_some() {
            let mut p_approx = self.p_exact;
            let mut wy_approx = 0.0_f64;
            let mut p_dn = self.p_dn;
            for g in &self.groups {
                let v_up = add_up(g.sigma2_up, t_up);
                let w_dn = div_dn_pos(1.0, v_up);
                p_dn = add_dn(p_dn, w_dn);
                let w = 1.0 / (g.sigma2 + t_up);
                p_approx += w;
                wy_approx += w * g.dy;
            }
            let m_hat = wy_approx / p_approx;
            let (m2_dn, _) = sq_bounds(m_hat, m_hat);
            let mut loss_dn = mul_dn_nn(self.p_dn, m2_dn);
            // Interval `[grad_dn, grad_up]` for `p * m_hat - sum w_i (dy_i - m_hat)`.
            let (mut grad_dn, mut grad_up) = mul_nonneg_signed(self.p_dn, self.p_up, m_hat, m_hat);
            for g in &self.groups {
                let v_dn = add_dn(g.sigma2_dn, t_up);
                let v_up = add_up(g.sigma2_up, t_up);
                let w_dn = div_dn_pos(1.0, v_up);
                let w_up = div_up_pos(1.0, v_dn);
                let d_dn = sub_dn(g.dy_dn, m_hat);
                let d_up = sub_up(g.dy_up, m_hat);
                let (d2_dn, _) = sq_bounds(d_dn, d_up);
                let term_dn = mul_dn_nn(w_dn, d2_dn);
                loss_dn = if loss_dn == 0.0 {
                    term_dn
                } else if term_dn == 0.0 {
                    loss_dn
                } else {
                    add_dn(loss_dn, term_dn).max(0.0)
                };
                let (wd_dn, wd_up) = mul_nonneg_signed(w_dn, w_up, d_dn, d_up);
                grad_dn = sub_dn(grad_dn, wd_up);
                grad_up = sub_up(grad_up, wd_dn);
            }
            let g_abs_up = grad_dn.abs().max(grad_up.abs());
            let corr_up = div_up_pos(mul_up_nn(g_abs_up, g_abs_up), p_dn);
            let res_dn = sub_dn(loss_dn, corr_up).max(0.0);

            let ln_p_dn = ln_dn(p_dn);
            let neg_half_ln_p_up = if ln_p_dn >= 0.0 {
                -mul_dn_nn(0.5, ln_p_dn)
            } else {
                mul_up_nn(0.5, -ln_p_dn)
            };
            sub_up(neg_half_ln_p_up, mul_dn_nn(0.5, res_dn))
        } else {
            let mut quad_dn = 0.0_f64;
            for g in &self.groups {
                let v_up = add_up(g.sigma2_up, t_up);
                let w_dn = div_dn_pos(1.0, v_up);
                let (d2_dn, _) = sq_bounds(g.dy_dn, g.dy_up);
                let term_dn = mul_dn_nn(w_dn, d2_dn);
                quad_dn = if quad_dn == 0.0 {
                    term_dn
                } else if term_dn == 0.0 {
                    quad_dn
                } else {
                    add_dn(quad_dn, term_dn).max(0.0)
                };
            }
            -mul_dn_nn(0.5, quad_dn)
        }
    }

    /// Outward-UP bound on `lim_{t -> inf} rising(t) = -(1/2) log p` (or `0.0` if `mu` fixed).
    fn rising_terminal_up(&self) -> f64 {
        if self.mu_prior.is_some() {
            let ln_p_dn = ln_dn(self.p_dn);
            if ln_p_dn >= 0.0 {
                -mul_dn_nn(0.5, ln_p_dn)
            } else {
                mul_up_nn(0.5, -ln_p_dn)
            }
        } else {
            0.0
        }
    }

    /// Outward-DOWN bound on `falling(t)` evaluated at `t_up` (strictly decreasing in `t`).
    fn falling_dn_at(&self, t_up: f64) -> f64 {
        let mut sum_up = 0.0_f64;
        for (i, g) in self.groups.iter().enumerate() {
            let v_up = add_up(g.sigma2_up, t_up);
            let l_up = ln_up(v_up);
            sum_up = if i == 0 { l_up } else { add_up(sum_up, l_up) };
        }
        if sum_up >= 0.0 {
            -mul_up_nn(0.5, sum_up)
        } else {
            mul_dn_nn(0.5, -sum_up)
        }
    }

    /// Outward-UP bound on `falling(t)` evaluated at `t_dn` (strictly decreasing in `t`).
    fn falling_up_at(&self, t_dn: f64) -> f64 {
        let mut sum_dn = 0.0_f64;
        for (i, g) in self.groups.iter().enumerate() {
            let v_dn = add_dn(g.sigma2_dn, t_dn);
            let l_dn = ln_dn(v_dn);
            sum_dn = if i == 0 { l_dn } else { add_dn(sum_dn, l_dn) };
        }
        if sum_dn >= 0.0 {
            -mul_dn_nn(0.5, sum_dn)
        } else {
            mul_up_nn(0.5, -sum_dn)
        }
    }

    /// Constructs one certified [`RawSqueezeBin`] for `[a, b)` (interior) or `[a, pi/2)` (terminal).
    fn make_bin(&self, a: f64, b: Option<f64>) -> RawSqueezeBin {
        let (tan_a_dn, tan_a_up, t_a_dn, _t_a_up) = self.var_bounds(a);
        match b {
            Some(b_val) => {
                let (tan_b_dn, tan_b_up, _t_b_dn, t_b_up) = self.var_bounds(b_val);
                let (g_lo_opt, g_hi) = self.tau_prior.prior_ratio_bin_bounds(
                    tan_a_dn,
                    tan_a_up,
                    Some(tan_b_dn),
                    Some(tan_b_up),
                );
                let lo_log = add_dn(
                    add_dn(self.rising_dn_at(t_a_dn), self.falling_dn_at(t_b_up)),
                    g_lo_opt.unwrap_or(0.0),
                );
                let hi_log = add_up(
                    add_up(self.rising_up_at(t_b_up), self.falling_up_at(t_a_dn)),
                    g_hi,
                );
                let w_dn = sub_dn(b_val, a).max(0.0);
                let w_up = sub_up(b_val, a);
                RawSqueezeBin {
                    lo_x: a,
                    hi_x: b_val,
                    width_dn: w_dn,
                    width_up: w_up,
                    lower_log_density: Some(lo_log),
                    upper_log_density: hi_log,
                    is_terminal: false,
                }
            }
            None => {
                // Terminal bin `[a, pi/2)`: lower density is strictly 0 (`CollapsedCore.binLower`).
                let (_, g_hi) = self
                    .tau_prior
                    .prior_ratio_bin_bounds(tan_a_dn, tan_a_up, None, None);
                let hi_log = add_up(
                    add_up(self.rising_terminal_up(), self.falling_up_at(t_a_dn)),
                    g_hi,
                );
                let w_dn = sub_dn(PI_HALF_DN, a).max(0.0);
                let w_up = sub_up(PI_HALF_UP, a);
                RawSqueezeBin {
                    lo_x: a,
                    hi_x: FRAC_PI_2,
                    width_dn: w_dn,
                    width_up: w_up,
                    lower_log_density: None,
                    upper_log_density: hi_log,
                    is_terminal: true,
                }
            }
        }
    }

    /// Build a certified uniform-grid envelope over `[0, pi/2)` with `n_bins >= 2` bins.
    ///
    /// Doubling `n_bins` (`2 -> 4 -> 8 -> ... -> 4096`) produces nested partitions, guaranteeing
    /// monotonic tightening of `[log Z_lb, log Z_ub]` (`CollapsedCoreEvidence.enclosure_refinement_monotone`).
    ///
    /// # Errors
    /// Returns [`SqueezeError`] if `n_bins < 2` or envelope/quadrature certification fails.
    pub fn build_uniform_envelope(
        &self,
        n_bins: usize,
    ) -> Result<PiecewiseSqueezeEnvelope, SqueezeError> {
        if n_bins < 2 {
            return Err(SqueezeError::InvalidPartition {
                reason: format!("need at least 2 bins, got {n_bins}"),
            });
        }
        let mut raw = Vec::with_capacity(n_bins);
        for k in 0..n_bins {
            let a = if k == 0 {
                0.0
            } else {
                FRAC_PI_2 * ((k as f64) / (n_bins as f64))
            };
            let b = if k + 1 < n_bins {
                Some(FRAC_PI_2 * (((k + 1) as f64) / (n_bins as f64)))
            } else {
                None
            };
            raw.push(self.make_bin(a, b));
        }
        // `n_bins` distinct endpoints evaluated (0..n_bins-1).
        self.finalize_envelope(&raw, n_bins as u64)
    }

    /// Build a certified adaptive-bisection envelope with `n_bins >= 2` bins by greedily
    /// splitting the bin with the largest linear gap contribution `w_up * (hi - lo)`.
    ///
    /// Every split is certified by `CollapsedCoreEvidence.collapsedCore_split_bounds_tighten`
    /// and `enclosure_refinement_monotone` to monotonically tighten `[log Z_lb, log Z_ub]`.
    ///
    /// # Errors
    /// Returns [`SqueezeError`] if `n_bins < 2` or envelope/quadrature certification fails.
    pub fn build_adaptive_envelope(
        &self,
        n_bins: usize,
    ) -> Result<PiecewiseSqueezeEnvelope, SqueezeError> {
        if n_bins < 2 {
            return Err(SqueezeError::InvalidPartition {
                reason: format!("need at least 2 bins, got {n_bins}"),
            });
        }
        // Seed from `k_init = min(n_bins, 16)` even uniform bins across `[0, pi/2)` so the
        // reference shift `max_k U_k` is already close to the true peak (preventing coarse
        // 2-bin terminal upper bounds from distorting early gap scores) while keeping `pi/4`
        // on a bin boundary and preserving exact nested refinement across `2, 4, 8, 16, ...`.
        let k_init = if n_bins <= 16 { n_bins } else { 16 };
        let mut init_bins = Vec::with_capacity(k_init);
        let mut shift = f64::NEG_INFINITY;
        for k in 0..k_init {
            let a = if k == 0 {
                0.0
            } else {
                FRAC_PI_2 * ((k as f64) / (k_init as f64))
            };
            let b = if k + 1 < k_init {
                Some(FRAC_PI_2 * (((k + 1) as f64) / (k_init as f64)))
            } else {
                None
            };
            let bin = self.make_bin(a, b);
            shift = shift.max(bin.upper_log_density);
            init_bins.push(bin);
        }
        if k_init == n_bins {
            return self.finalize_envelope(&init_bins, k_init as u64);
        }

        #[derive(Clone, Copy)]
        struct HeapEntry {
            gap: f64,
            bin: RawSqueezeBin,
        }
        impl PartialEq for HeapEntry {
            fn eq(&self, other: &Self) -> bool {
                self.gap.total_cmp(&other.gap).is_eq()
            }
        }
        impl Eq for HeapEntry {}
        impl PartialOrd for HeapEntry {
            fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for HeapEntry {
            fn cmp(&self, other: &Self) -> core::cmp::Ordering {
                self.gap.total_cmp(&other.gap)
            }
        }

        let gap_score = |bin: &RawSqueezeBin, ref_shift: f64| -> f64 {
            let hi = (bin.upper_log_density - ref_shift).exp();
            let lo = bin.lower_log_density.map_or(0.0, |l| (l - ref_shift).exp());
            bin.width_up * (hi - lo).max(0.0)
        };

        let mut heap = BinaryHeap::with_capacity(n_bins);
        for bin in init_bins {
            heap.push(HeapEntry {
                gap: gap_score(&bin, shift),
                bin,
            });
        }

        let mut splits = 0_u64;
        let mut unsplit = Vec::new();
        while heap.len() + unsplit.len() < n_bins {
            let Some(top) = heap.pop() else {
                break;
            };
            let mid = 0.5 * (top.bin.lo_x + top.bin.hi_x);
            if !(mid > top.bin.lo_x && mid < top.bin.hi_x) {
                unsplit.push(top.bin);
                continue;
            }
            splits += 1;
            let left = self.make_bin(top.bin.lo_x, Some(mid));
            let right = if top.bin.is_terminal {
                self.make_bin(mid, None)
            } else {
                self.make_bin(mid, Some(top.bin.hi_x))
            };
            heap.push(HeapEntry {
                gap: gap_score(&left, shift),
                bin: left,
            });
            heap.push(HeapEntry {
                gap: gap_score(&right, shift),
                bin: right,
            });
        }

        let mut raw: Vec<RawSqueezeBin> = heap.into_iter().map(|e| e.bin).collect();
        raw.extend(unsplit);
        raw.sort_by(|a, b| a.lo_x.total_cmp(&b.lo_x));
        // Each initial bin plus each adaptive bisection evaluates 2 bin bounds.
        let envelope_evals = (k_init as u64).saturating_add(splits.saturating_mul(2));
        self.finalize_envelope(&raw, envelope_evals)
    }

    /// Finalizes a raw partition into a validated envelope and attaches the high-precision
    /// adaptive Gauss-Legendre point estimate `log Z_full`, verifying zero-slack containment
    /// `log_z_lb <= log_z_full <= log_z_ub`.
    fn finalize_envelope(
        &self,
        raw: &[RawSqueezeBin],
        envelope_evals: u64,
    ) -> Result<PiecewiseSqueezeEnvelope, SqueezeError> {
        let mut env = PiecewiseSqueezeEnvelope::from_raw_bins(
            raw,
            0.0,
            FRAC_PI_2,
            self.log_const_dn,
            self.log_const_up,
        )?;
        let (quad_log_z, quad_evals) = self.quadrature_log_z_counted(env.log_shift);
        env.setup_evals = envelope_evals.saturating_add(quad_evals);
        env.attach_verified_point_log_z(quad_log_z)?;
        Ok(env)
    }

    /// High-precision adaptive Gauss-Legendre quadrature for `log Z_full` on `(0, pi/2)`.
    #[must_use]
    pub fn quadrature_log_z(&self, log_shift: f64) -> f64 {
        self.quadrature_log_z_counted(log_shift).0
    }

    fn quadrature_log_z_counted(&self, log_shift: f64) -> (f64, u64) {
        let mut evals = 0_u64;
        let mut integrand = |u: f64| {
            if u <= 0.0 || u >= FRAC_PI_2 {
                0.0
            } else {
                evals += 1;
                (self.ell(u) - log_shift).exp()
            }
        };
        // Split at pi/4 so HalfNormal / HalfStudentT peak and steep regions integrate to ~1e-15.
        let mid = 0.5 * FRAC_PI_2;
        let i1 = integrate_adaptive(&mut integrand, 0.0, mid, 1e-14);
        let i2 = integrate_adaptive(&mut integrand, mid, FRAC_PI_2, 1e-14);
        ((i1 + i2).ln() + log_shift + self.log_const_exact, evals)
    }

    /// Sample exact `TV = 0` i.i.d. draws of `(mu_opt, log_tau)` across `n_chains x draws_per_chain`
    /// with exact analytical conditional back-substitution `mu | tau, y ~ N(mode(t), 1/P(t))`.
    ///
    /// # Errors
    /// Returns [`SqueezeError`] if envelope construction, squeeze rejection, or analytical
    /// back-substitution fails closed.
    pub fn sample_exact(
        &self,
        n_bins: usize,
        n_chains: usize,
        draws_per_chain: usize,
        seed: u64,
        parallel: bool,
    ) -> Result<CollapsedCoreSampleOutput, SqueezeError> {
        self.sample_exact_budgeted(n_bins, n_chains, draws_per_chain, seed, parallel, None)
    }

    /// Budgeted variant of [`Self::sample_exact`] honoring an optional hard cap `max_evals`
    /// across envelope construction, quadrature `log Z` certification, and full sampling evals.
    ///
    /// # Errors
    /// Returns [`SqueezeError::BudgetExceeded`] if setup + sampling evaluations exceed
    /// `max_evals`, or any [`SqueezeError`] from envelope construction or sampling.
    pub fn sample_exact_budgeted(
        &self,
        n_bins: usize,
        n_chains: usize,
        draws_per_chain: usize,
        seed: u64,
        parallel: bool,
        max_evals: Option<u64>,
    ) -> Result<CollapsedCoreSampleOutput, SqueezeError> {
        if let Some(cap) = max_evals {
            // Cheap pre-check so tiny budgets decline before spending any envelope evaluations.
            let min_setup = (n_bins as u64).saturating_add(90);
            if cap < min_setup {
                return Err(SqueezeError::BudgetExceeded {
                    max_evals: cap,
                    used_evals: 0,
                });
            }
        }
        let env = self.build_adaptive_envelope(n_bins)?;
        let setup_evals = env.setup_evals();
        let remaining = match max_evals {
            Some(cap) => {
                if setup_evals > cap {
                    return Err(SqueezeError::BudgetExceeded {
                        max_evals: cap,
                        used_evals: setup_evals,
                    });
                }
                Some(cap - setup_evals)
            }
            None => None,
        };
        let (u_chains, telemetry) = env
            .sample_chains_budgeted(
                &|u| self.ell(u),
                n_chains,
                draws_per_chain,
                seed,
                parallel,
                remaining,
            )
            .map_err(|e| match e {
                SqueezeError::BudgetExceeded { used_evals, .. } => SqueezeError::BudgetExceeded {
                    max_evals: max_evals.unwrap_or(0),
                    used_evals: setup_evals.saturating_add(used_evals),
                },
                other => other,
            })?;

        let backsample_chain = |ci: usize| -> Result<Vec<(Option<f64>, f64)>, SqueezeError> {
            let ch = &u_chains[ci];
            let mut out = Vec::with_capacity(ch.len());
            for (di, &u) in ch.iter().enumerate() {
                let tau = self.s_exact * u.tan();
                let log_tau = tau.ln();
                if !tau.is_finite() || !(tau > 0.0) || !log_tau.is_finite() {
                    return Err(SqueezeError::NonFiniteTarget { x: u, value: tau });
                }
                let mu_draw =
                    if let Some((mean, sd, _prec)) = self.conditional_mu_given_var(tau * tau) {
                        let mut rng = sampling::stream(
                            seed,
                            PhaseDomain::Production,
                            ci as u64,
                            StreamTag::CollapsedCoreMu,
                            di as u64,
                        );
                        let mu_val = mean + sd * rng.normal_f64();
                        if !mu_val.is_finite() {
                            return Err(SqueezeError::NonFiniteTarget {
                                x: u,
                                value: mu_val,
                            });
                        }
                        Some(mu_val)
                    } else {
                        None
                    };
                out.push((mu_draw, log_tau));
            }
            Ok(out)
        };

        let lifted: Vec<Result<Vec<(Option<f64>, f64)>, SqueezeError>> = if parallel {
            par_map(n_chains, backsample_chain)
        } else {
            (0..n_chains).map(backsample_chain).collect()
        };

        let mut draws = Vec::with_capacity(n_chains);
        for res in lifted {
            draws.push(res?);
        }

        Ok(CollapsedCoreSampleOutput {
            draws,
            enclosure: env.enclosure(),
            telemetry,
        })
    }
}

/// Complete output of [`CollapsedNormalHierarchy::sample_exact`].
#[derive(Clone, Debug)]
pub struct CollapsedCoreSampleOutput {
    /// Exact i.i.d. draws `[C][N]` of `(Option<mu>, log_tau)` in unconstrained space.
    pub draws: Vec<Vec<(Option<f64>, f64)>>,
    /// Certified zero-slack `[log Z_lb, log Z_ub]` enclosure and exact `log Z_full` point value.
    pub enclosure: CertifiedLogZEnclosure,
    /// Squeeze rejection acceptance and evaluation telemetry.
    pub telemetry: SqueezeTelemetry,
}

// ---------------------------------------------------------------------------
// Strictly general structural FactorGraph extractor (Stage-0 ModelGraph path)
// ---------------------------------------------------------------------------

/// Structurally extracted 1D collapsed-core hierarchy from a [`FactorGraph`].
#[derive(Clone, Debug)]
pub struct FactorGraphCollapsedCore {
    /// Validated hierarchical normal core for squeeze rejection & evidence enclosure.
    pub hierarchy: CollapsedNormalHierarchy,
    /// Unconstrained coordinate index of `log_tau` in `reduced_graph`.
    pub tau_red_idx: usize,
    /// Optional unconstrained coordinate index of `mu` in `reduced_graph` (and its prior
    /// `(mean, sd)`) when `planner::compile` retained `mu` alongside `tau` (`red_dim == 2`).
    /// `None` when `planner::compile` already eliminated `mu` (`red_dim == 1`).
    pub mu_red_idx: Option<(usize, f64, f64)>,
    /// Known exact additive log-density offset of `FactorGraph` relative to the normalized
    /// density (e.g. `-ln(2)` when Stan's untruncated `cauchy(0, s)` is placed on a
    /// `LowerBound(0.0)` variable without an explicit `+ ln(2)` truncation constant).
    pub graph_log_offset: f64,
    /// Whether `graph_log_offset == 0.0` (exact normalized prior).
    pub is_exact_normalized_prior: bool,
}

fn tape_const(tape: &LocalTape, node: u32) -> Option<f64> {
    match tape.nodes.get(node as usize)? {
        TNode::Const(c) if c.is_finite() => Some(*c),
        _ => None,
    }
}

fn tape_slot(tape: &LocalTape, node: u32) -> Option<usize> {
    match tape.nodes.get(node as usize)? {
        TNode::Slot(s) => Some(*s),
        _ => None,
    }
}

fn tape_is_tau_expr(
    tape: &LocalTape,
    node: u32,
    tau_slot: usize,
    tau_is_positive_block: bool,
) -> bool {
    if tau_is_positive_block {
        tape_slot(tape, node) == Some(tau_slot)
    } else {
        matches!(
            tape.nodes.get(node as usize),
            Some(TNode::Un(UnOp::Exp, inner)) if tape_slot(tape, *inner) == Some(tau_slot)
        )
    }
}

/// Match `mu_expr + tau_expr * Slot(eta)` (in any additive/multiplicative operand order).
fn tape_match_nc_mean(
    tape: &LocalTape,
    node: u32,
    mu_slot: Option<usize>,
    fixed_mu: Option<f64>,
    tau_slot: usize,
    tau_is_positive_block: bool,
) -> Option<(usize, Option<f64>)> {
    let check_mu = |n: u32| -> Option<Option<f64>> {
        if let Some(ms) = mu_slot {
            (tape_slot(tape, n) == Some(ms)).then_some(None)
        } else if let Some(c) = tape_const(tape, n) {
            match fixed_mu {
                Some(prev) if prev == c => Some(Some(c)),
                None => Some(Some(c)),
                _ => None,
            }
        } else {
            None
        }
    };
    let check_tau_eta = |n: u32| -> Option<usize> {
        let Some(TNode::Bin(BinOp::Mul, a, b)) = tape.nodes.get(n as usize) else {
            return None;
        };
        if tape_is_tau_expr(tape, *a, tau_slot, tau_is_positive_block) {
            tape_slot(tape, *b)
        } else if tape_is_tau_expr(tape, *b, tau_slot, tau_is_positive_block) {
            tape_slot(tape, *a)
        } else {
            None
        }
    };

    // Case 1: `mu + tau * eta` or `tau * eta + mu`.
    if let Some(TNode::Bin(BinOp::Add, lhs, rhs)) = tape.nodes.get(node as usize) {
        if let (Some(c_opt), Some(eta)) = (check_mu(*lhs), check_tau_eta(*rhs)) {
            return Some((eta, c_opt));
        }
        if let (Some(c_opt), Some(eta)) = (check_mu(*rhs), check_tau_eta(*lhs)) {
            return Some((eta, c_opt));
        }
    }
    // Case 2: `fixed_mu == 0` omitted -> bare `tau * eta`.
    if mu_slot.is_none()
        && fixed_mu.is_none_or(|c| c == 0.0)
        && let Some(eta) = check_tau_eta(node)
    {
        return Some((eta, Some(0.0)));
    }
    None
}

/// Structurally detect whether `graph` (whose Stage-0 Gaussian collapse reduced to 1D
/// `log_tau` or 2D `(mu, log_tau)`) is a certified 1D collapsed-core hierarchical normal model.
///
/// Strictly general: ZERO model-name or dimension-count dispatch. Inspects only variable
/// block types and factor expressions; caller MUST still verify the exact log-density
/// identity against `plan.reduced()` at probe points before activating.
#[must_use]
pub fn extract_collapsed_core_from_factor_graph(
    graph: &FactorGraph,
    reduced_graph: &FactorGraph,
) -> Option<FactorGraphCollapsedCore> {
    if !(reduced_graph.dim() == 1 || reduced_graph.dim() == 2)
        || graph.has_opaque()
        || graph.n_discrete() != 0
    {
        return None;
    }
    let red_scalar_blocks: Vec<_> = reduced_graph
        .blocks()
        .iter()
        .filter(|b| b.unc_dim > 0)
        .collect();
    if red_scalar_blocks.len() != reduced_graph.dim()
        || red_scalar_blocks
            .iter()
            .any(|b| b.unc_dim != 1 || b.con_dim != 1)
    {
        return None;
    }

    // Identify `tau` (and optional `mu` if `reduced_graph.dim() == 2`) strictly by block support.
    let (tau_red_block, mu_red_block_opt) = if reduced_graph.dim() == 1 {
        (red_scalar_blocks[0], None)
    } else {
        let mut pos_blk = None;
        let mut cont_blk = None;
        for &b in &red_scalar_blocks {
            match b.ty {
                VarType::Constrained(SupportConstraint::LowerBound(0.0)) => {
                    if pos_blk.is_some() {
                        return None;
                    }
                    pos_blk = Some(b);
                }
                VarType::Continuous => {
                    if cont_blk.is_some() {
                        return None;
                    }
                    cont_blk = Some(b);
                }
                _ => return None,
            }
        }
        (pos_blk?, Some(cont_blk?))
    };

    let orig_tau_block = graph
        .blocks()
        .iter()
        .find(|b| b.name == tau_red_block.name)?;
    if orig_tau_block.unc_dim != 1 || orig_tau_block.con_dim != 1 {
        return None;
    }
    let tau_red_idx = tau_red_block.unc_offset;
    let tau_slot = orig_tau_block.con_offset;
    let tau_is_positive = matches!(
        orig_tau_block.ty,
        VarType::Constrained(SupportConstraint::LowerBound(lo)) if lo == 0.0
    );
    if !tau_is_positive && orig_tau_block.ty != VarType::Continuous {
        return None;
    }

    // All non-tau blocks must be unconstrained continuous variables (eliminated by Stage-0).
    for b in graph.blocks() {
        if b.con_offset == tau_slot {
            continue;
        }
        if b.ty != VarType::Continuous {
            return None;
        }
    }

    // Pass 1: identify tau prior, optional constant expression offsets, and candidate scalar
    // normal priors (`x ~ Normal(const, const)` or `StdNormal(x)`).
    let mut tau_prior: Option<ScalePrior1D> = None;
    let mut graph_log_offset = 0.0_f64;
    let mut has_explicit_log_tau_jac = false;
    let mut tau_factor_indices: Vec<usize> = Vec::new();
    let mut const_normal_priors: BTreeMap<usize, (f64, f64, usize)> = BTreeMap::new();
    let mut std_normal_slots: BTreeMap<usize, usize> = BTreeMap::new();

    for (fi, f) in graph.factors().iter().enumerate() {
        match &f.kind {
            FactorKind::Cauchy => {
                if f.args.len() == 3
                    && tape_is_tau_expr(&f.tape, f.args[0], tau_slot, tau_is_positive)
                    && tape_const(&f.tape, f.args[1]) == Some(0.0)
                    && let Some(s) = tape_const(&f.tape, f.args[2])
                    && s > 0.0
                {
                    if tau_prior.is_some() {
                        return None;
                    }
                    tau_prior = Some(ScalePrior1D::HalfCauchy { scale: s });
                    graph_log_offset -= LN_2;
                    tau_factor_indices.push(fi);
                }
            }
            FactorKind::Normal => {
                if f.args.len() == 3 {
                    if tape_is_tau_expr(&f.tape, f.args[0], tau_slot, tau_is_positive)
                        && tape_const(&f.tape, f.args[1]) == Some(0.0)
                        && let Some(s) = tape_const(&f.tape, f.args[2])
                        && s > 0.0
                    {
                        if tau_prior.is_some() {
                            return None;
                        }
                        tau_prior = Some(ScalePrior1D::HalfNormal { scale: s });
                        graph_log_offset -= LN_2;
                        tau_factor_indices.push(fi);
                    } else if let (Some(slot), Some(m), Some(sd)) = (
                        tape_slot(&f.tape, f.args[0]),
                        tape_const(&f.tape, f.args[1]),
                        tape_const(&f.tape, f.args[2]),
                    ) && slot != tau_slot
                        && sd > 0.0
                    {
                        if const_normal_priors.insert(slot, (m, sd, fi)).is_some() {
                            return None;
                        }
                    }
                }
            }
            FactorKind::StudentT => {
                if f.args.len() == 4
                    && tape_is_tau_expr(&f.tape, f.args[0], tau_slot, tau_is_positive)
                    && let Some(nu) = tape_const(&f.tape, f.args[1])
                    && nu >= 1.0
                    && tape_const(&f.tape, f.args[2]) == Some(0.0)
                    && let Some(s) = tape_const(&f.tape, f.args[3])
                    && s > 0.0
                {
                    if tau_prior.is_some() {
                        return None;
                    }
                    tau_prior = Some(ScalePrior1D::HalfStudentT { df: nu, scale: s });
                    graph_log_offset -= LN_2;
                    tau_factor_indices.push(fi);
                }
            }
            FactorKind::Exponential => {
                if f.args.len() == 2
                    && tape_is_tau_expr(&f.tape, f.args[0], tau_slot, tau_is_positive)
                    && let Some(rate) = tape_const(&f.tape, f.args[1])
                    && rate > 0.0
                {
                    if tau_prior.is_some() {
                        return None;
                    }
                    tau_prior = Some(ScalePrior1D::Exponential { rate });
                    tau_factor_indices.push(fi);
                }
            }
            FactorKind::StdNormal => {
                if f.args.len() == 1
                    && let Some(slot) = tape_slot(&f.tape, f.args[0])
                    && slot != tau_slot
                {
                    if std_normal_slots.insert(slot, fi).is_some() {
                        return None;
                    }
                }
            }
            FactorKind::Expression if f.args.len() == 1 => {
                if let Some(c) = tape_const(&f.tape, f.args[0]) {
                    graph_log_offset += c;
                    tau_factor_indices.push(fi);
                } else if !tau_is_positive && tape_slot(&f.tape, f.args[0]) == Some(tau_slot) {
                    if has_explicit_log_tau_jac {
                        return None;
                    }
                    has_explicit_log_tau_jac = true;
                    tau_factor_indices.push(fi);
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }

    let tau_prior = tau_prior?;
    if !tau_is_positive && !has_explicit_log_tau_jac {
        // Without `+ log_tau` Jacobian on a Continuous log_tau block, density is in log-tau
        // coordinates without the positive-support Jacobian; decline cleanly.
        return None;
    }

    // Pass 2: determine whether this is a centered hierarchy (`theta_j ~ Normal(mu, tau)`)
    // or a non-centered hierarchy (`eta_j ~ N(0, 1)`, `y_i ~ Normal(mu + tau * eta_j, sigma_i)`).
    let mut centered_latents: BTreeMap<usize, usize> = BTreeMap::new(); // theta_slot -> prior_fi
    let mut mu_slot_opt: Option<usize> = None;
    let mut fixed_mu_opt: Option<f64> = None;

    for (fi, f) in graph.factors().iter().enumerate() {
        if tau_factor_indices.contains(&fi) {
            continue;
        }
        if matches!(f.kind, FactorKind::Normal)
            && f.args.len() == 3
            && let Some(slot) = tape_slot(&f.tape, f.args[0])
            && slot != tau_slot
            && tape_is_tau_expr(&f.tape, f.args[2], tau_slot, tau_is_positive)
        {
            if let Some(ms) = tape_slot(&f.tape, f.args[1]) {
                if ms == tau_slot || ms == slot {
                    return None;
                }
                match mu_slot_opt {
                    None => mu_slot_opt = Some(ms),
                    Some(prev) if prev == ms => {}
                    Some(_) => return None,
                }
            } else {
                let c = tape_const(&f.tape, f.args[1])?;
                match fixed_mu_opt {
                    None => fixed_mu_opt = Some(c),
                    Some(prev) if prev == c => {}
                    Some(_) => return None,
                }
            }
            if centered_latents.insert(slot, fi).is_some() {
                return None;
            }
        }
    }

    if mu_slot_opt.is_some() && fixed_mu_opt.is_some() {
        return None;
    }

    // Accumulate observations per group slot with outward-rounded sufficient statistics.
    let mut used_factors = vec![false; graph.factors().len()];
    for &fi in &tau_factor_indices {
        used_factors[fi] = true;
    }
    let mut group_accs: BTreeMap<usize, OutwardGroupAcc> = BTreeMap::new();

    if !centered_latents.is_empty() {
        // Centered mode: all observations must be `Normal(Const(y), Slot(theta_j), Const(sigma))`.
        for (&slot, &fi) in &centered_latents {
            used_factors[fi] = true;
            group_accs.entry(slot).or_default();
        }
        if let Some(ms) = mu_slot_opt {
            let &(_, _, mu_fi) = const_normal_priors.get(&ms)?;
            used_factors[mu_fi] = true;
        }
        for (fi, f) in graph.factors().iter().enumerate() {
            if used_factors[fi] {
                continue;
            }
            if !matches!(f.kind, FactorKind::Normal) || f.args.len() != 3 {
                return None;
            }
            let y = tape_const(&f.tape, f.args[0])?;
            let slot = tape_slot(&f.tape, f.args[1])?;
            let sd = tape_const(&f.tape, f.args[2])?;
            group_accs.get_mut(&slot)?.push(y, sd)?;
            used_factors[fi] = true;
        }
    } else {
        // Non-centered mode: `eta_j ~ N(0, 1)` and `y_i ~ Normal(mu + tau * eta_j, sigma_i)`.
        // Collect all standard-normal latent slots (`StdNormal(eta)` or `Normal(eta, 0, 1)`).
        let mut nc_latents: BTreeMap<usize, usize> = std_normal_slots.clone();
        for (&slot, &(m, sd, fi)) in &const_normal_priors {
            if m == 0.0 && sd == 1.0 && !nc_latents.contains_key(&slot) {
                // Might be either `eta` or `mu ~ N(0, 1)`; resolve using observation factors below.
                nc_latents.insert(slot, fi);
            }
        }
        // Scan observation factors `Normal(Const(y), mu + tau * eta_j, Const(sigma))`.
        let mut eta_slots_seen: BTreeMap<usize, OutwardGroupAcc> = BTreeMap::new();
        for (fi, f) in graph.factors().iter().enumerate() {
            if used_factors[fi] {
                continue;
            }
            if !matches!(f.kind, FactorKind::Normal) || f.args.len() != 3 {
                continue;
            }
            let Some(y) = tape_const(&f.tape, f.args[0]) else {
                continue;
            };
            let Some(sd) = tape_const(&f.tape, f.args[2]) else {
                continue;
            };
            // Try matching against a `mu` slot or a constant `fixed_mu`.
            let matched = if let Some(ms) = mu_slot_opt {
                tape_match_nc_mean(
                    &f.tape,
                    f.args[1],
                    Some(ms),
                    None,
                    tau_slot,
                    tau_is_positive,
                )
            } else {
                // First try matching any candidate `mu` slot in `const_normal_priors`.
                let mut found = None;
                for &cand_mu in const_normal_priors.keys() {
                    if let Some((eta, _)) = tape_match_nc_mean(
                        &f.tape,
                        f.args[1],
                        Some(cand_mu),
                        None,
                        tau_slot,
                        tau_is_positive,
                    ) && eta != cand_mu
                        && nc_latents.contains_key(&eta)
                    {
                        mu_slot_opt = Some(cand_mu);
                        found = Some((eta, None));
                        break;
                    }
                }
                if found.is_none() {
                    if let Some((eta, c_opt)) = tape_match_nc_mean(
                        &f.tape,
                        f.args[1],
                        None,
                        fixed_mu_opt,
                        tau_slot,
                        tau_is_positive,
                    ) && nc_latents.contains_key(&eta)
                    {
                        if let Some(c) = c_opt {
                            fixed_mu_opt = Some(c);
                        }
                        found = Some((eta, c_opt));
                    }
                }
                found
            };
            let (eta, _) = matched?;
            if !nc_latents.contains_key(&eta) {
                return None;
            }
            eta_slots_seen.entry(eta).or_default().push(y, sd)?;
            used_factors[fi] = true;
        }
        if eta_slots_seen.is_empty() {
            return None;
        }
        for &eta in eta_slots_seen.keys() {
            let &eta_fi = nc_latents.get(&eta)?;
            used_factors[eta_fi] = true;
        }
        if let Some(ms) = mu_slot_opt {
            if eta_slots_seen.contains_key(&ms) {
                return None;
            }
            let &(_, _, mu_fi) = const_normal_priors.get(&ms)?;
            used_factors[mu_fi] = true;
        }
        group_accs = eta_slots_seen;
    }

    // ZERO unaccounted factors permitted!
    if !used_factors.iter().all(|&u| u) {
        return None;
    }
    // Every latent slot in `graph` must be accounted for (`tau`, optional `mu`, and `group_accs`).
    let expected_slots = 1 + usize::from(mu_slot_opt.is_some()) + group_accs.len();
    if graph.dim() != expected_slots {
        return None;
    }

    let (mu_prior, fixed_mu, mu_red_idx) = match mu_slot_opt {
        Some(ms) => {
            let &(m0, sd, _) = const_normal_priors.get(&ms)?;
            let red_idx = if let Some(mu_rb) = mu_red_block_opt {
                let orig_mu = graph.blocks().iter().find(|b| b.name == mu_rb.name)?;
                if orig_mu.con_offset != ms {
                    return None;
                }
                Some((mu_rb.unc_offset, m0, sd))
            } else {
                None
            };
            (Some(GaussianLocationPrior { mean: m0, sd }), m0, red_idx)
        }
        None => {
            if mu_red_block_opt.is_some() {
                return None;
            }
            (None, fixed_mu_opt?, None)
        }
    };

    let groups: Vec<CollapsedNormalGroup> = group_accs
        .into_values()
        .filter(|g| g.count > 0)
        .map(OutwardGroupAcc::into_group)
        .collect();
    if groups.is_empty() {
        return None;
    }

    let hierarchy = CollapsedNormalHierarchy::new(mu_prior, fixed_mu, tau_prior, &groups).ok()?;
    let is_exact_normalized_prior = graph_log_offset.abs() < 1e-15;
    Some(FactorGraphCollapsedCore {
        hierarchy,
        tau_red_idx,
        mu_red_idx,
        graph_log_offset,
        is_exact_normalized_prior,
    })
}
