//! Sealed independent certificate verification (Layer 0 — native pure Rust, BLAS-free, portable to wasm32).
//!
//! Co-locates the module-private [`CertificateSeal`], serializable [`UnverifiedProofArtifact`],
//! sealed [`VerifiedCertificate`] (NO `Deserialize`, ZERO public constructor), [`GuaranteeLevel`],
//! and the pure-Rust independent verifiers [`CrownOsVerifier`] (Paper 05) and
//! [`SteinSosVerifier`] (Paper 09).

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Module-private unforgeable witness token.
///
/// ZERO public constructor and ZERO constructor accepting a boolean/success flag.
/// Only the co-located verifiers inside `numenomics_core::cert` can construct this token.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CertificateSeal(());

/// Kind of mathematical proof carried by an [`UnverifiedProofArtifact`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProofKind {
    /// Paper 05: CROWN-OS* box-partition & outward-rounded interval upper bound.
    CrownOs,
    /// Paper 09: Stein-SOS PSD Gram factorization & exact-dyadic dual polynomial residual.
    SteinSos,
}

/// Outward-rounded closed IEEE-754 interval `[lo, hi]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    /// Guaranteed lower bound.
    pub lo: f64,
    /// Guaranteed upper bound.
    pub hi: f64,
}

/// Conservative ULP safety margin applied outward to platform `f64::exp` and `f64::ln`.
///
/// Rust's `std` delegates `f64::exp` and `f64::ln` to the platform `libm`, which on standard
/// targets (glibc, musl, macOS, Windows UCRT, WASM/musl) is accurate to `< 1 ULP`
/// (typically `<= 0.51 ULP`) without a formal language-level ULP guarantee. Stepping 8 ULPs
/// outward provides a wide portable safety buffer, supplemented by the caller-supplied
/// additive `transcendental_error_envelope` applied outward to BOTH lower and upper cell masses.
const TRANSCENDENTAL_ULP_MARGIN: u32 = 8;

#[inline]
fn step_down_ulps(mut x: f64, steps: u32) -> f64 {
    for _ in 0..steps {
        x = x.next_down();
    }
    x
}

#[inline]
fn step_up_ulps(mut x: f64, steps: u32) -> f64 {
    for _ in 0..steps {
        x = x.next_up();
    }
    x
}

impl Interval {
    /// Construct a validated finite interval `[lo, hi]` with `lo <= hi`.
    #[must_use]
    pub fn new(lo: f64, hi: f64) -> Option<Self> {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            Some(Self { lo, hi })
        } else {
            None
        }
    }

    /// Construct a degenerate point interval `[x, x]`.
    #[inline]
    #[must_use]
    pub const fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    /// Outward-rounded interval addition.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || rhs.lo.is_nan() || rhs.hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        let lo = (self.lo + rhs.lo).next_down();
        let hi = (self.hi + rhs.hi).next_up();
        if lo.is_nan() || hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        Self { lo, hi }
    }

    /// Outward-rounded interval subtraction.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || rhs.lo.is_nan() || rhs.hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        let lo = (self.lo - rhs.hi).next_down();
        let hi = (self.hi - rhs.lo).next_up();
        if lo.is_nan() || hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        Self { lo, hi }
    }

    /// Outward-rounded interval multiplication.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || rhs.lo.is_nan() || rhs.hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        let p1 = self.lo * rhs.lo;
        let p2 = self.lo * rhs.hi;
        let p3 = self.hi * rhs.lo;
        let p4 = self.hi * rhs.hi;
        if p1.is_nan() || p2.is_nan() || p3.is_nan() || p4.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        let lo = p1.min(p2).min(p3).min(p4).next_down();
        let hi = p1.max(p2).max(p3).max(p4).next_up();
        Self { lo, hi }
    }

    /// Outward-rounded interval square `[min x^2, max x^2]`.
    #[inline]
    #[must_use]
    pub fn sq(self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() {
            return Self {
                lo: f64::NAN,
                hi: f64::NAN,
            };
        }
        let a = self.lo * self.lo;
        let b = self.hi * self.hi;
        let hi = a.max(b).next_up();
        let lo = if self.lo <= 0.0 && self.hi >= 0.0 {
            0.0
        } else {
            a.min(b).next_down().max(0.0)
        };
        Self { lo, hi }
    }

    /// Conservative outward-rounded lower bound on `exp(x)` ([`TRANSCENDENTAL_ULP_MARGIN`] ULPs
    /// downward, clamped `>= 0`). Propagates `NaN` (including `-NaN`).
    #[inline]
    #[must_use]
    pub fn exp_lower(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if !x.is_finite() {
            return if x.is_sign_negative() {
                0.0
            } else {
                f64::INFINITY
            };
        }
        step_down_ulps(x.exp(), TRANSCENDENTAL_ULP_MARGIN).max(0.0)
    }

    /// Conservative outward-rounded upper bound on `exp(x)` ([`TRANSCENDENTAL_ULP_MARGIN`] ULPs
    /// upward). Propagates `NaN` (including `-NaN`).
    #[inline]
    #[must_use]
    pub fn exp_upper(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if !x.is_finite() {
            return if x.is_sign_negative() {
                0.0
            } else {
                f64::INFINITY
            };
        }
        step_up_ulps(x.exp(), TRANSCENDENTAL_ULP_MARGIN)
    }

    /// Conservative outward-rounded lower bound on `ln(x)` for `x > 0`
    /// ([`TRANSCENDENTAL_ULP_MARGIN`] ULPs downward). Propagates `NaN` (including `-NaN`).
    #[inline]
    #[must_use]
    pub fn ln_lower(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if !x.is_finite() || x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        step_down_ulps(x.ln(), TRANSCENDENTAL_ULP_MARGIN)
    }

    /// Conservative outward-rounded upper bound on `ln(x)` for `x > 0`
    /// ([`TRANSCENDENTAL_ULP_MARGIN`] ULPs upward). Propagates `NaN` (including `-NaN`).
    #[inline]
    #[must_use]
    pub fn ln_upper(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if !x.is_finite() {
            return if x.is_sign_positive() {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        if x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        step_up_ulps(x.ln(), TRANSCENDENTAL_ULP_MARGIN)
    }
}

/// Single box cell in a CROWN-OS* domain partition (Paper 05).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrownOsCell {
    /// Lower coordinates of the box cell in `R^d`.
    pub lower: Vec<f64>,
    /// Upper coordinates of the box cell in `R^d`.
    pub upper: Vec<f64>,
    /// Linear upper-bound slope vector `a_k` on the cell (`log_target(x) <= a_k^T x + c_k`).
    pub linear_slope: Vec<f64>,
    /// Linear upper-bound intercept `c_k` on the cell.
    pub linear_intercept: f64,
    /// Claimed upper bound on the integral mass `int_{cell} exp(log_target(x)) dx`.
    pub claimed_cell_mass_upper: f64,
}

/// Untrusted proof artifact for Paper 05 (`CROWN-OS*`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrownOsProofArtifact {
    /// Lower corner of the bounded domain box `B`.
    pub domain_lower: Vec<f64>,
    /// Upper corner of the bounded domain box `B`.
    pub domain_upper: Vec<f64>,
    /// Disjoint box partition cells covering `B`.
    pub cells: Vec<CrownOsCell>,
    /// Claimed global exterior tail ceiling on `R^d \ B`.
    pub exterior_tail_ceiling: f64,
    /// Non-negative certified transcendental error envelope added outward per cell.
    pub transcendental_error_envelope: f64,
}

/// Single-sided Stein-SOS polynomial certificate `(g, L)` for Paper 09.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SteinSosSideProof {
    /// Test polynomial coefficients `g(x) = sum_k g_k x^k`.
    pub g_coeffs: Vec<f64>,
    /// Monomial basis size `m` (`Q = L * L^T` is `m x m`, degree `2*(m-1)`).
    pub gram_dim: usize,
    /// Row-major `gram_dim x gram_dim` lower-triangular Cholesky factor `L` with `L_{ii} >= 0`.
    pub gram_cholesky_lower: Vec<f64>,
}

/// Untrusted proof artifact for Paper 09 (`Stein-SOS`).
///
/// Contains NO artifact-chosen `[lower, upper]` bound candidates: [`SteinSosVerifier`] computes
/// the certified lower and upper endpoints directly from the verified polynomial identities:
/// - Lower: `h(x) - c_lo = (A g_lo)(x) + m(x)^T (L_lo L_lo^T) m(x)`
/// - Upper: `c_hi - h(x) = (A g_hi)(x) + m(x)^T (L_hi L_hi^T) m(x)`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SteinSosProofArtifact {
    /// Lower-bound Stein-SOS proof `(g_lo, L_lo)`.
    pub lower_proof: SteinSosSideProof,
    /// Upper-bound Stein-SOS proof `(g_hi, L_hi)`.
    pub upper_proof: SteinSosSideProof,
    /// Maximum allowed `L_inf` residual on non-constant (`k >= 1`) polynomial coefficients.
    pub tolerance: f64,
}

/// Variant payload inside [`UnverifiedProofArtifact`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ProofInputs {
    /// Paper 05 proof inputs.
    CrownOs(CrownOsProofArtifact),
    /// Paper 09 proof inputs.
    SteinSos(SteinSosProofArtifact),
}

/// Wire/disk representation of a proof artifact (`Serialize + Deserialize`).
///
/// Deserializing bytes ALWAYS yields an [`UnverifiedProofArtifact`] — NEVER a [`VerifiedCertificate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnverifiedProofArtifact {
    /// SHA-256 (or canonical 32-byte) digest of the target specification.
    pub target_digest: [u8; 32],
    /// Claimed lower bound of the certified interval.
    pub claimed_lower: f64,
    /// Claimed upper bound of the certified interval.
    pub claimed_upper: f64,
    /// Proof system kind.
    pub proof_kind: ProofKind,
    /// Replayable proof inputs.
    pub proof_inputs: ProofInputs,
}

/// Sealed, private-field verified certificate.
///
/// Intentionally DOES NOT implement `Deserialize` and exposes ZERO public constructors.
/// Constructible ONLY inside `numenomics_core::cert` by [`CrownOsVerifier`], [`SteinSosVerifier`],
/// or [`verify_proof_artifact`] after every mathematical check passes.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedCertificate {
    target_digest: [u8; 32],
    verified_lower: f64,
    verified_upper: f64,
    verifier_id: &'static str,
    residual_margin: f64,
    artifact: UnverifiedProofArtifact,
    _seal: CertificateSeal,
}

impl VerifiedCertificate {
    /// Module-private constructor callable ONLY by co-located verifiers in `numenomics_core::cert`.
    fn mint(
        target_digest: [u8; 32],
        verified_lower: f64,
        verified_upper: f64,
        verifier_id: &'static str,
        residual_margin: f64,
        artifact: UnverifiedProofArtifact,
        seal: CertificateSeal,
    ) -> Self {
        Self {
            target_digest,
            verified_lower,
            verified_upper,
            verifier_id,
            residual_margin,
            artifact,
            _seal: seal,
        }
    }

    /// Verified target digest.
    #[must_use]
    pub const fn target_digest(&self) -> &[u8; 32] {
        &self.target_digest
    }

    /// Verified lower endpoint.
    #[must_use]
    pub const fn verified_lower(&self) -> f64 {
        self.verified_lower
    }

    /// Verified upper endpoint.
    #[must_use]
    pub const fn verified_upper(&self) -> f64 {
        self.verified_upper
    }

    /// Identifier of the pure-Rust verifier that minted this certificate.
    #[must_use]
    pub const fn verifier_id(&self) -> &'static str {
        self.verifier_id
    }

    /// Verified residual or outward-rounding margin recorded by the verifier.
    #[must_use]
    pub const fn residual_margin(&self) -> f64 {
        self.residual_margin
    }

    /// Export replayable proof inputs; re-deserializing them yields [`UnverifiedProofArtifact`].
    #[must_use]
    pub const fn to_unverified_artifact(&self) -> &UnverifiedProofArtifact {
        &self.artifact
    }
}

/// Reason why independent certificate verification did not mint a [`VerifiedCertificate`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UncertifiedReason {
    /// Artifact `target_digest` did not match the verification target's digest.
    TargetDigestMismatch,
    /// Artifact `proof_kind` did not match the proof inputs or verifier.
    ProofKindMismatch,
    /// A required numeric field was `NaN` or infinite.
    NonFiniteInput,
    /// `claimed_lower > claimed_upper` or verified endpoints violate claimed enclosure.
    InvalidEndpointOrder,
    /// Box partition does not completely cover the declared domain box.
    UncoveredDomainPartition,
    /// A box cell is degenerate, dimension-mismatched, outside the domain, or overlaps another cell.
    OverlappingOrInvalidCell,
    /// Computed outward-rounded bound violates the claimed upper/lower bound or target envelope.
    BoundViolation,
    /// Gram factor is malformed, non-lower-triangular, or fails PSD check.
    NonPsdGramMatrix,
    /// Exact-dyadic dual polynomial residual exceeds the certified tolerance.
    ResidualExceedsMargin,
    /// Stein operator does not define a normalizable polynomial-potential density on `R`
    /// (requires constant `p_1 > 0`, odd `deg(p_0) >= 1`, and strictly negative leading `p_0`).
    UnnormalizableSteinOperator,
    /// Missing or invalid problem assumptions.
    MissingAssumptions {
        /// Human-readable detail.
        detail: String,
    },
}

/// Error returned by [`verify_proof_artifact`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("certificate verification failed: {reason:?}")]
pub struct CertVerifyError {
    /// Structured reason for verification failure.
    pub reason: UncertifiedReason,
}

impl CertVerifyError {
    #[inline]
    const fn new(reason: UncertifiedReason) -> Self {
        Self { reason }
    }
}

/// Live epistemic status attached to every [`crate::result::InferenceResult`].
///
/// Intentionally DOES NOT implement `Deserialize`: untrusted wire bytes can never
/// fabricate `GuaranteeLevel::Certified`.
#[derive(Clone, Debug, PartialEq)]
pub enum GuaranteeLevel {
    /// Standard Monte Carlo / numerical estimate backed by empirical diagnostics.
    Empirical,
    /// Deterministic replayable trajectory or exact-invariance MH transition under stated precision.
    ExactReplay,
    /// Issued EXCLUSIVELY by the co-located pure-Rust verifiers in `numenomics_core::cert`.
    Certified(Box<VerifiedCertificate>),
    /// Verification was requested/applicable but failed, was skipped, or lacked assumptions.
    Uncertified {
        /// Structured reason verification did not certify.
        reason: UncertifiedReason,
    },
}

/// Verifier-trusted target representation for Paper 05 (`CROWN-OS*`).
///
/// Supplies sound outward-rounded interval enclosures of `log_target(x)` on any axis-aligned
/// box cell `[cell_lower, cell_upper]`, plus a verifier-trusted upper bound on the exterior
/// integral mass `int_{R^d \ B} exp(log_target(x)) dx`.
pub trait IntervalBoundTarget: core::fmt::Debug + Send + Sync {
    /// Expected canonical 32-byte digest of this target.
    fn target_digest(&self) -> [u8; 32];

    /// Ambient dimension `d` of the target domain.
    fn dim(&self) -> usize;

    /// Exact point evaluation of `log_target(x)` for rejection sampling and slope estimation.
    ///
    /// Returns `None` if `x` is outside the target support, dimension-mismatched, or non-finite.
    /// Must NEVER approximate `log_target(x)` by taking the midpoint of a wide interval enclosure.
    fn eval_log_density_point(&self, x: &[f64]) -> Option<f64>;

    /// Sound outward-rounded enclosure `[lo, hi]` of `log_target(x)` for all `x` in
    /// `[cell_lower, cell_upper]`.
    fn log_target_interval(&self, cell_lower: &[f64], cell_upper: &[f64]) -> Option<Interval>;

    /// Verifier-trusted upper bound on `int_{R^d \ B} exp(log_target(x)) dx` outside `B`.
    fn exterior_tail_upper_bound(&self, domain_lower: &[f64], domain_upper: &[f64]) -> Option<f64>;

    /// Sound outward-rounded upper bound on `sup_{x in cell} (log_target(x) - (slope^T x + intercept))`.
    ///
    /// Default implementation uses `log_target_interval(cell).hi - inf_{x in cell}(slope^T x + intercept)`,
    /// which is always sound; structured algebraic targets may override with a tighter enclosure.
    fn log_target_minus_affine_upper(
        &self,
        cell_lower: &[f64],
        cell_upper: &[f64],
        slope: &[f64],
        intercept: f64,
    ) -> Option<f64> {
        let log_iv = self.log_target_interval(cell_lower, cell_upper)?;
        let mut aff_min = Interval::point(intercept);
        for j in 0..cell_lower.len() {
            let s = slope[j];
            let corner = if s >= 0.0 {
                cell_lower[j]
            } else {
                cell_upper[j]
            };
            aff_min = aff_min.add(Interval::point(s).mul(Interval::point(corner)));
        }
        let diff = log_iv.sub(aff_min);
        if diff.hi.is_finite() {
            Some(diff.hi)
        } else {
            None
        }
    }
}

/// Built-in verifier-trusted diagonal quadratic log-target:
/// `log_target(x) = const_term + sum_j (linear[j] * x_j - 0.5 * quad_prec[j] * x_j^2)`
/// with `quad_prec[j] >= 0.0` (concave quadratic / Gaussian log-density family).
#[derive(Clone, Debug, PartialEq)]
pub struct QuadraticLogTarget {
    /// Expected 32-byte target digest.
    pub target_digest: [u8; 32],
    /// Constant log-density term `c_0`.
    pub const_term: f64,
    /// Linear coefficients `b_j` (length `d`).
    pub linear: Vec<f64>,
    /// Non-negative diagonal quadratic precisions `q_j >= 0` (length `d`).
    pub quad_prec: Vec<f64>,
    /// Verifier-trusted upper bound on exterior integral mass `int_{R^d \ B} exp(log_target(x)) dx`.
    pub exterior_tail_bound: f64,
}

impl IntervalBoundTarget for QuadraticLogTarget {
    fn target_digest(&self) -> [u8; 32] {
        self.target_digest
    }

    fn dim(&self) -> usize {
        self.linear.len()
    }

    fn eval_log_density_point(&self, x: &[f64]) -> Option<f64> {
        let d = self.linear.len();
        if d == 0 || self.quad_prec.len() != d || x.len() != d || !self.const_term.is_finite() {
            return None;
        }
        let mut acc = self.const_term;
        for (j, &xj) in x.iter().enumerate().take(d) {
            let q = self.quad_prec[j];
            let b = self.linear[j];
            if !q.is_finite() || q < 0.0 || !b.is_finite() || !xj.is_finite() {
                return None;
            }
            acc += b * xj - 0.5 * q * (xj * xj);
        }
        if acc.is_finite() { Some(acc) } else { None }
    }

    fn log_target_interval(&self, cell_lower: &[f64], cell_upper: &[f64]) -> Option<Interval> {
        let d = self.linear.len();
        if d == 0
            || self.quad_prec.len() != d
            || cell_lower.len() != d
            || cell_upper.len() != d
            || !self.const_term.is_finite()
        {
            return None;
        }
        let mut acc = Interval::point(self.const_term);
        for j in 0..d {
            let q = self.quad_prec[j];
            let b = self.linear[j];
            if !q.is_finite() || q < 0.0 || !b.is_finite() {
                return None;
            }
            let x_iv = Interval::new(cell_lower[j], cell_upper[j])?;
            let lin_iv = Interval::point(b).mul(x_iv);
            // Outward-rounded 0.5 * q so subnormal q = 2^-1074 never underflows its upper bound to 0.
            let half_q_raw = Interval::point(0.5).mul(Interval::point(q));
            let half_q = Interval {
                lo: half_q_raw.lo.max(0.0),
                hi: half_q_raw.hi,
            };
            let quad_iv = half_q.mul(x_iv.sq());
            acc = acc.add(lin_iv.sub(quad_iv));
        }
        if acc.lo.is_finite() && acc.hi.is_finite() {
            Some(acc)
        } else {
            None
        }
    }

    fn exterior_tail_upper_bound(&self, domain_lower: &[f64], domain_upper: &[f64]) -> Option<f64> {
        // Compute a genuine outward-rounded analytical Gaussian exterior tail upper bound
        // for the supplied domain box B = prod_j [L_j, U_j] via coordinate-wise Mills ratio
        // and union bound:
        //   int_{R^d \ B} exp(c_0 + sum_j (b_j x_j - 0.5 q_j x_j^2)) dx
        //     <= C * sum_j (prod_{k != j} sqrt(2*pi / q_k)) *
        //        (exp(-0.5 q_j r_{j,lo}^2) / (q_j r_{j,lo}) + exp(-0.5 q_j r_{j,hi}^2) / (q_j r_{j,hi}))
        // where mu_j = b_j / q_j, r_{j,lo} = mu_j - L_j > 0, r_{j,hi} = U_j - mu_j > 0,
        // and C = exp(c_0 + sum_k b_k^2 / (2 q_k)).
        let d = self.linear.len();
        if d == 0
            || self.quad_prec.len() != d
            || domain_lower.len() != d
            || domain_upper.len() != d
            || !self.const_term.is_finite()
        {
            return None;
        }
        for j in 0..d {
            let q = self.quad_prec[j];
            let b = self.linear[j];
            let lo = domain_lower[j];
            let hi = domain_upper[j];
            if !q.is_finite()
                || q < 0.0
                || !b.is_finite()
                || !lo.is_finite()
                || !hi.is_finite()
                || lo >= hi
            {
                return None;
            }
            // Non-positive precision means the quadratic is not integrable on R^d.
            if q == 0.0 {
                return Some(f64::INFINITY);
            }
        }

        let two_pi_hi = (2.0 * core::f64::consts::PI).next_up();
        let mut log_c_hi = self.const_term;
        let mut log_z_axis_hi = Vec::with_capacity(d);
        let mut r_lo_vec = Vec::with_capacity(d);
        let mut r_hi_vec = Vec::with_capacity(d);

        for j in 0..d {
            let q = self.quad_prec[j];
            let b = self.linear[j];
            let lo = domain_lower[j];
            let hi = domain_upper[j];

            // Outward enclosure of mode mu_j = b_j / q_j.
            let mu_lo = (b / q).next_down();
            let mu_hi = (b / q).next_up();
            if !mu_lo.is_finite() || !mu_hi.is_finite() {
                return Some(f64::INFINITY);
            }

            // Conservative lower bounds on distances from mode to box walls.
            let r_lo = (mu_lo - lo).next_down();
            let r_hi = (hi - mu_hi).next_down();
            if r_lo <= 0.0 || r_hi <= 0.0 {
                // Box does not strictly contain the mode -> Mills ratio bound does not apply.
                return Some(f64::INFINITY);
            }
            r_lo_vec.push(r_lo);
            r_hi_vec.push(r_hi);

            // Peak log-density contribution b_j^2 / (2 q_j).
            let b_sq_hi = Interval::point(b).sq().hi;
            let two_q_lo = (2.0 * q).next_down();
            if two_q_lo <= 0.0 {
                return Some(f64::INFINITY);
            }
            let peak_j_hi = (b_sq_hi / two_q_lo).next_up();
            log_c_hi = (log_c_hi + peak_j_hi).next_up();

            // Upper bound on log(sqrt(2*pi / q_j)) = 0.5 * ln(2*pi / q_j).
            let ratio_hi = (two_pi_hi / q).next_up();
            let log_z_j = (0.5 * Interval::ln_upper(ratio_hi)).next_up();
            log_z_axis_hi.push(log_z_j);
        }

        let mut total_tail = 0.0_f64;
        for j in 0..d {
            let q = self.quad_prec[j];
            let half_q_lo = Interval::point(0.5).mul(Interval::point(q)).lo.max(0.0);

            let mut log_other_z_hi = log_c_hi;
            for (k, &lz) in log_z_axis_hi.iter().enumerate() {
                if k != j {
                    log_other_z_hi = (log_other_z_hi + lz).next_up();
                }
            }

            for r in [r_lo_vec[j], r_hi_vec[j]] {
                let r_sq_lo = Interval::point(r).sq().lo;
                let exp_arg_lo = (half_q_lo * r_sq_lo).next_down().max(0.0);
                let qr_lo = (q * r).next_down();
                if qr_lo <= 0.0 || !qr_lo.is_finite() {
                    return Some(f64::INFINITY);
                }
                let log_qr_lo = Interval::ln_lower(qr_lo);
                // log(C * prod_{k!=j} Z_k * exp(-0.5 q r^2) / (q r))
                let log_side_hi = ((log_other_z_hi - exp_arg_lo).next_up() - log_qr_lo).next_up();
                let side_hi = Interval::exp_upper(log_side_hi);
                if !side_hi.is_finite() {
                    return Some(f64::INFINITY);
                }
                total_tail = (total_tail + side_hi).next_up();
            }
        }
        Some(total_tail)
    }

    fn log_target_minus_affine_upper(
        &self,
        cell_lower: &[f64],
        cell_upper: &[f64],
        slope: &[f64],
        intercept: f64,
    ) -> Option<f64> {
        // Exact concave maximization of:
        //   (const_term - intercept) + sum_j [ (b_j - slope_j) x_j - 0.5 q_j x_j^2 ]
        // over x_j in [lo_j, hi_j], computed with outward-rounded interval arithmetic.
        let d = self.linear.len();
        if d == 0
            || self.quad_prec.len() != d
            || cell_lower.len() != d
            || cell_upper.len() != d
            || slope.len() != d
            || !self.const_term.is_finite()
            || !intercept.is_finite()
        {
            return None;
        }
        let mut upper = Interval::point(self.const_term).sub(Interval::point(intercept));
        for j in 0..d {
            let q = self.quad_prec[j];
            let b = self.linear[j];
            let a = slope[j];
            let lo = cell_lower[j];
            let hi = cell_upper[j];
            if !q.is_finite()
                || q < 0.0
                || !b.is_finite()
                || !a.is_finite()
                || !lo.is_finite()
                || !hi.is_finite()
                || lo > hi
            {
                return None;
            }
            let diff_lin = Interval::point(b).sub(Interval::point(a));
            let half_q_raw = Interval::point(0.5).mul(Interval::point(q));
            let half_q = Interval {
                lo: half_q_raw.lo.max(0.0),
                hi: half_q_raw.hi,
            };
            let eval_at = |x: f64| -> Interval {
                let t1 = diff_lin.mul(Interval::point(x));
                let t2 = half_q.mul(Interval::point(x).sq());
                t1.sub(t2)
            };
            let e_lo = eval_at(lo).hi;
            let e_hi = eval_at(hi).hi;
            if e_lo.is_nan() || e_hi.is_nan() {
                return None;
            }
            let mut term_hi = e_lo.max(e_hi);
            if q > 0.0 {
                // Stationary point x* = (b - a) / q; if in [lo, hi], value is (b - a)^2 / (2 q).
                let x_star_lo = (diff_lin.lo / q).next_down();
                let x_star_hi = (diff_lin.hi / q).next_up();
                if x_star_hi >= lo && x_star_lo <= hi {
                    let num_sq = diff_lin.sq().hi;
                    let denom_lo = (2.0 * q).next_down();
                    if denom_lo > 0.0 {
                        let peak_hi = (num_sq / denom_lo).next_up();
                        if peak_hi.is_nan() {
                            return None;
                        }
                        term_hi = term_hi.max(peak_hi);
                    } else {
                        return None;
                    }
                }
            }
            upper = upper.add(Interval::point(term_hi));
        }
        if upper.hi.is_finite() {
            Some(upper.hi)
        } else {
            None
        }
    }
}

/// Target specification supplied to [`CrownOsVerifier`].
#[derive(Clone, Debug)]
pub struct CrownOsTargetSpec {
    /// Expected domain box lower corner.
    pub domain_lower: Vec<f64>,
    /// Expected domain box upper corner.
    pub domain_upper: Vec<f64>,
    /// Verifier-trusted target representation evaluated via outward-rounded interval arithmetic.
    pub target: Arc<dyn IntervalBoundTarget>,
}

/// Target specification supplied to [`SteinSosVerifier`].
#[derive(Clone, Debug, PartialEq)]
pub struct SteinSosTargetSpec {
    /// Expected 32-byte target digest.
    pub target_digest: [u8; 32],
    /// Observable polynomial `h(x) = sum_k h_k x^k` whose expectation `E[h(X)]` is bounded.
    pub observable_poly: Vec<f64>,
    /// Polynomial `p_0(x)` of Stein operator `(A g)(x) = p_1(x) g'(x) + p_0(x) g(x)`.
    pub stein_p0: Vec<f64>,
    /// Polynomial `p_1(x)` of Stein operator `(A g)(x) = p_1(x) g'(x) + p_0(x) g(x)`.
    pub stein_p1: Vec<f64>,
    /// Optional certified upper bounds `M_k >= E[|X|^k]` for `k = 1, 2, ...` (`abs_moment_bounds[k - 1]`).
    /// When empty, non-constant (`k >= 1`) polynomial residuals must be **exact zero** in dyadic arithmetic.
    pub abs_moment_bounds: Vec<f64>,
}

impl SteinSosTargetSpec {
    /// Compute the canonical SHA-256 digest of this Stein-SOS target specification.
    ///
    /// Hashes the domain tag `"numenomics:stein-sos:target:v1"` followed by length-prefixed
    /// canonical little-endian IEEE-754 bits (normalizing `-0.0` to `+0.0`) of
    /// `observable_poly`, `stein_p0`, `stein_p1`, and `abs_moment_bounds`.
    #[must_use]
    pub fn canonical_digest(&self) -> [u8; 32] {
        const DOMAIN_TAG: &[u8] = b"numenomics:stein-sos:target:v1";
        let total_f64s = self.observable_poly.len()
            + self.stein_p0.len()
            + self.stein_p1.len()
            + self.abs_moment_bounds.len();
        let mut buf = Vec::with_capacity(DOMAIN_TAG.len() + 4 * 8 + total_f64s * 8);
        buf.extend_from_slice(DOMAIN_TAG);
        for slice in [
            self.observable_poly.as_slice(),
            self.stein_p0.as_slice(),
            self.stein_p1.as_slice(),
            self.abs_moment_bounds.as_slice(),
        ] {
            let len = u64::try_from(slice.len()).unwrap_or(u64::MAX);
            buf.extend_from_slice(&len.to_le_bytes());
            for &v in slice {
                let bits = if v == 0.0 {
                    0.0_f64.to_bits()
                } else if v.is_nan() {
                    f64::NAN.to_bits()
                } else {
                    v.to_bits()
                };
                buf.extend_from_slice(&bits.to_le_bytes());
            }
        }
        sha256_bytes(&buf)
    }
}

/// Unified target specification for [`verify_proof_artifact`].
#[derive(Clone, Debug)]
pub enum VerificationTarget<'a> {
    /// Paper 05 target specification.
    CrownOs(&'a CrownOsTargetSpec),
    /// Paper 09 target specification.
    SteinSos(&'a SteinSosTargetSpec),
}

mod private {
    pub trait Sealed {}
    impl Sealed for super::CrownOsVerifier {}
    impl Sealed for super::SteinSosVerifier {}
}

/// Sealed trait implemented exclusively by co-located verifiers in `numenomics_core::cert`.
pub trait CertificateVerifier: private::Sealed {
    /// Target specification checked against the proof artifact.
    type TargetSpec;

    /// Independently check `artifact` against `target`.
    /// Returns `GuaranteeLevel::Certified(Box<VerifiedCertificate>)` ONLY if every check passes.
    fn verify(
        &self,
        artifact: &UnverifiedProofArtifact,
        target: &Self::TargetSpec,
    ) -> GuaranteeLevel;
}

/// Pure-Rust, BLAS-free Paper 05 (`CROWN-OS*`) verifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrownOsVerifier;

/// Pure-Rust, BLAS-free Paper 09 (`Stein-SOS`) verifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SteinSosVerifier;

// ============================================================================
// Paper 05 (CROWN-OS*) exact partition & interval helpers
// ============================================================================

fn boxes_overlap_strictly(a_lo: &[f64], a_hi: &[f64], b_lo: &[f64], b_hi: &[f64]) -> bool {
    debug_assert_eq!(a_lo.len(), a_hi.len());
    debug_assert_eq!(a_lo.len(), b_lo.len());
    debug_assert_eq!(a_lo.len(), b_hi.len());
    for j in 0..a_lo.len() {
        let overlap_lo = a_lo[j].max(b_lo[j]);
        let overlap_hi = a_hi[j].min(b_hi[j]);
        if overlap_lo >= overlap_hi {
            return false;
        }
    }
    true
}

#[inline]
fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Compact flat arena of axis-aligned boxes `[lo_0..lo_{d-1}, hi_0..hi_{d-1}]`
/// with `-0.0` normalized to `+0.0` so `f64::total_cmp` matches real order `<`.
struct BoxArena {
    dim: usize,
    coords: Vec<f64>,
}

impl BoxArena {
    fn with_capacity(dim: usize, cap_boxes: usize) -> Self {
        Self {
            dim,
            coords: Vec::with_capacity(cap_boxes.saturating_mul(2 * dim)),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.coords.len() / (2 * self.dim)
    }

    fn push_cell(&mut self, lower: &[f64], upper: &[f64]) -> usize {
        let id = self.len();
        self.coords.extend(lower.iter().map(|&v| normalize_zero(v)));
        self.coords.extend(upper.iter().map(|&v| normalize_zero(v)));
        id
    }

    fn push_clamped_hi(&mut self, src_id: usize, axis: usize, split_val: f64) -> usize {
        let id = self.len();
        let stride = 2 * self.dim;
        let base = src_id * stride;
        let start = self.coords.len();
        self.coords.extend_from_within(base..base + stride);
        self.coords[start + self.dim + axis] = split_val;
        id
    }

    fn push_clamped_lo(&mut self, src_id: usize, axis: usize, split_val: f64) -> usize {
        let id = self.len();
        let stride = 2 * self.dim;
        let base = src_id * stride;
        let start = self.coords.len();
        self.coords.extend_from_within(base..base + stride);
        self.coords[start + axis] = split_val;
        id
    }

    #[inline]
    fn truncate(&mut self, num_boxes: usize) {
        self.coords.truncate(num_boxes * 2 * self.dim);
    }

    #[inline]
    fn lo(&self, id: usize, axis: usize) -> f64 {
        self.coords[id * 2 * self.dim + axis]
    }

    #[inline]
    fn hi(&self, id: usize, axis: usize) -> f64 {
        self.coords[id * 2 * self.dim + self.dim + axis]
    }

    #[inline]
    fn lo_slice(&self, id: usize) -> &[f64] {
        let base = id * 2 * self.dim;
        &self.coords[base..base + self.dim]
    }

    #[inline]
    fn hi_slice(&self, id: usize) -> &[f64] {
        let base = id * 2 * self.dim + self.dim;
        &self.coords[base..base + self.dim]
    }

    #[inline]
    fn covers(&self, id: usize, box_lo: &[f64], box_hi: &[f64]) -> bool {
        let lo = self.lo_slice(id);
        let hi = self.hi_slice(id);
        for j in 0..self.dim {
            if lo[j] > box_lo[j] || hi[j] < box_hi[j] {
                return false;
            }
        }
        true
    }

    #[inline]
    fn overlap_strictly(&self, a: usize, b: usize) -> bool {
        boxes_overlap_strictly(
            self.lo_slice(a),
            self.hi_slice(a),
            self.lo_slice(b),
            self.hi_slice(b),
        )
    }
}

/// 1D sweep-line endpoint event. Closings (`is_open = false`) sort BEFORE openings
/// (`is_open = true`) at identical coordinates (Lean `sweep_active_eq_straddling_card`).
#[derive(Clone, Copy)]
struct SweepEvent {
    coord: f64,
    box_id: usize,
    is_open: bool,
}

impl SweepEvent {
    #[inline]
    fn cmp_sweep(&self, other: &Self) -> core::cmp::Ordering {
        self.coord
            .total_cmp(&other.coord)
            .then_with(|| self.is_open.cmp(&other.is_open))
    }
}

struct BspScratch {
    side_marks: Vec<u8>,
    event_scratch: Vec<SweepEvent>,
    box_scratch: Vec<usize>,
    node_budget: usize,
}

/// Exact 2-box partition check for disjoint non-degenerate boxes `a, b` contained in
/// `[box_lo, box_hi]`.
#[allow(clippy::float_cmp)]
fn two_boxes_cover_exact(
    arena: &BoxArena,
    a: usize,
    b: usize,
    box_lo: &[f64],
    box_hi: &[f64],
) -> bool {
    let dim = arena.dim;
    let a_lo = arena.lo_slice(a);
    let a_hi = arena.hi_slice(a);
    let b_lo = arena.lo_slice(b);
    let b_hi = arena.hi_slice(b);

    for k in 0..dim {
        let ab_touch = a_lo[k] <= box_lo[k] && a_hi[k] == b_lo[k] && b_hi[k] >= box_hi[k];
        let ba_touch = b_lo[k] <= box_lo[k] && b_hi[k] == a_lo[k] && a_hi[k] >= box_hi[k];
        if !ab_touch && !ba_touch {
            continue;
        }
        let mut other_axes_full = true;
        for j in 0..dim {
            if j == k {
                continue;
            }
            if a_lo[j] > box_lo[j]
                || a_hi[j] < box_hi[j]
                || b_lo[j] > box_lo[j]
                || b_hi[j] < box_hi[j]
            {
                other_axes_full = false;
                break;
            }
        }
        if other_axes_full {
            return true;
        }
    }
    false
}

/// Unified `O(N log N)` sweep-line balanced-BSP exact disjoint partition verifier.
///
/// Precondition: every box in `active_boxes` is non-degenerate (`lo[j] < hi[j]`) and
/// contained in `[box_lo, box_hi]`, and `axis_events[k]` contains the exact sorted
/// `(lo, open)` and `(hi, close)` events for `active_boxes` along axis `k`.
///
/// Guarantees exact error precedence: `OverlappingOrInvalidCell` ALWAYS takes precedence
/// over `UncoveredDomainPartition`, matching the original disjoint-first semantics.
#[allow(clippy::too_many_lines, clippy::float_cmp)]
fn verify_bsp_exact_partition_rec(
    arena: &mut BoxArena,
    active_boxes: &mut [usize],
    axis_events: &mut [&mut [SweepEvent]],
    box_lo: &mut [f64],
    box_hi: &mut [f64],
    depth: usize,
    scratch: &mut BspScratch,
) -> Result<(), UncertifiedReason> {
    if scratch.node_budget == 0 {
        return Err(UncertifiedReason::UncoveredDomainPartition);
    }
    scratch.node_budget -= 1;

    let m = active_boxes.len();
    if m == 0 {
        return Err(UncertifiedReason::UncoveredDomainPartition);
    }
    if m == 1 {
        return if arena.covers(active_boxes[0], box_lo, box_hi) {
            Ok(())
        } else {
            Err(UncertifiedReason::UncoveredDomainPartition)
        };
    }
    if m == 2 {
        let a = active_boxes[0];
        let b = active_boxes[1];
        if arena.overlap_strictly(a, b) {
            return Err(UncertifiedReason::OverlappingOrInvalidCell);
        }
        return if two_boxes_cover_exact(arena, a, b, box_lo, box_hi) {
            Ok(())
        } else {
            Err(UncertifiedReason::UncoveredDomainPartition)
        };
    }

    // Leaf duplicate soundness (`leaf_duplicate_implies_overlap`):
    // if m >= 2 and any box completely covers [box_lo, box_hi], it strictly overlaps every
    // other non-degenerate box contained in [box_lo, box_hi].
    for &id in active_boxes.iter() {
        if arena.covers(id, box_lo, box_hi) {
            return Err(UncertifiedReason::OverlappingOrInvalidCell);
        }
    }

    let dim = arena.dim;
    // Best guillotine cut: (axis, split_coord, left_count, imbalance).
    let mut best_guillotine: Option<(usize, f64, usize, usize)> = None;
    // Best non-guillotine fallback: (axis, split_coord, straddlers, imbalance).
    let mut best_fallback: Option<(usize, f64, usize, usize)> = None;

    for offset in 0..dim {
        let axis = (depth + offset) % dim;
        let evs = &axis_events[axis];
        let mut active: isize = 0;
        let mut closed: usize = 0;
        let mut idx = 0;

        while idx < evs.len() {
            let coord = evs[idx].coord;
            // Closings (-1) are sorted before openings (+1) at equal coordinates.
            while idx < evs.len() && evs[idx].coord == coord && !evs[idx].is_open {
                active -= 1;
                closed += 1;
                idx += 1;
            }
            if coord > box_lo[axis] && coord < box_hi[axis] {
                let straddlers = usize::try_from(active).unwrap_or(0);
                if straddlers == 0 {
                    let imbalance = closed.abs_diff(m - closed);
                    let is_nontrivial = closed > 0 && closed < m;
                    let replace = match best_guillotine {
                        None => true,
                        Some((_, _, best_closed, best_imb)) => {
                            let best_nontrivial = best_closed > 0 && best_closed < m;
                            (is_nontrivial && !best_nontrivial)
                                || (is_nontrivial == best_nontrivial && imbalance < best_imb)
                        }
                    };
                    if replace {
                        best_guillotine = Some((axis, coord, closed, imbalance));
                    }
                } else if best_guillotine.is_none() {
                    let left_count = closed + straddlers;
                    let right_count = m - closed;
                    let imbalance = left_count.abs_diff(right_count);
                    let replace = match best_fallback {
                        None => true,
                        Some((_, _, best_strad, best_imb)) => {
                            straddlers < best_strad
                                || (straddlers == best_strad && imbalance < best_imb)
                        }
                    };
                    if replace {
                        best_fallback = Some((axis, coord, straddlers, imbalance));
                    }
                }
            }
            while idx < evs.len() && evs[idx].coord == coord {
                active += 1;
                idx += 1;
            }
        }

        // Exact balanced guillotine cut found on this axis: no need to scan remaining axes.
        if let Some((_, _, best_closed, best_imb)) = best_guillotine
            && best_closed > 0
            && best_closed < m
            && best_imb <= 1
        {
            break;
        }
    }

    if let Some((split_axis, split_val, left_count, _)) = best_guillotine {
        // Guillotine cut (`guillotine_exact_partition_iff`): partition active_boxes and
        // every presorted axis_events[k] in-place in O(d * m) with zero heap allocations.
        if scratch.side_marks.len() < arena.len() {
            scratch.side_marks.resize(arena.len(), 0);
        }
        scratch.box_scratch.clear();
        let mut w_left = 0_usize;
        for r in 0..m {
            let id = active_boxes[r];
            if arena.hi(id, split_axis) <= split_val {
                scratch.side_marks[id] = 0;
                active_boxes[w_left] = id;
                w_left += 1;
            } else {
                scratch.side_marks[id] = 1;
                scratch.box_scratch.push(id);
            }
        }
        debug_assert_eq!(w_left, left_count);
        active_boxes[w_left..].copy_from_slice(&scratch.box_scratch);
        scratch.box_scratch.clear();
        let (left_boxes, right_boxes) = active_boxes.split_at_mut(w_left);

        let left_ev_len = 2 * w_left;
        for evs in axis_events.iter_mut() {
            scratch.event_scratch.clear();
            let mut ew_left = 0_usize;
            for r in 0..evs.len() {
                let ev = evs[r];
                if scratch.side_marks[ev.box_id] == 0 {
                    evs[ew_left] = ev;
                    ew_left += 1;
                } else {
                    scratch.event_scratch.push(ev);
                }
            }
            debug_assert_eq!(ew_left, left_ev_len);
            evs[ew_left..].copy_from_slice(&scratch.event_scratch);
            scratch.event_scratch.clear();
        }

        // Split mutable slices into left/right views across all axes.
        let mut left_axis_refs: Vec<&mut [SweepEvent]> = Vec::with_capacity(dim);
        let mut right_axis_refs: Vec<&mut [SweepEvent]> = Vec::with_capacity(dim);
        for evs in axis_events.iter_mut() {
            let (l, r) = evs.split_at_mut(left_ev_len);
            left_axis_refs.push(l);
            right_axis_refs.push(r);
        }

        let saved_hi = box_hi[split_axis];
        box_hi[split_axis] = split_val;
        let left_res = verify_bsp_exact_partition_rec(
            arena,
            left_boxes,
            &mut left_axis_refs,
            box_lo,
            box_hi,
            depth + 1,
            scratch,
        );
        box_hi[split_axis] = saved_hi;
        if let Err(UncertifiedReason::OverlappingOrInvalidCell) = left_res {
            return left_res;
        }

        let saved_lo = box_lo[split_axis];
        box_lo[split_axis] = split_val;
        let right_res = verify_bsp_exact_partition_rec(
            arena,
            right_boxes,
            &mut right_axis_refs,
            box_lo,
            box_hi,
            depth + 1,
            scratch,
        );
        box_lo[split_axis] = saved_lo;
        if let Err(UncertifiedReason::OverlappingOrInvalidCell) = right_res {
            return right_res;
        }
        return left_res.and(right_res);
    }

    let Some((split_axis, split_val, _, _)) = best_fallback else {
        return Err(UncertifiedReason::UncoveredDomainPartition);
    };

    // Non-guillotine fallback (`clamped_cut_exact_partition_iff`, e.g. pinwheel tiling):
    // clamp straddling boxes to B_L and B_R and recurse on both halves.
    let saved_arena_len = arena.len();
    let mut left_boxes: Vec<usize> = Vec::with_capacity(m);
    let mut right_boxes: Vec<usize> = Vec::with_capacity(m);

    for &id in active_boxes.iter() {
        let lo = arena.lo(id, split_axis);
        let hi = arena.hi(id, split_axis);
        if lo < split_val {
            if hi <= split_val {
                left_boxes.push(id);
            } else {
                left_boxes.push(arena.push_clamped_hi(id, split_axis, split_val));
            }
        }
        if hi > split_val {
            if lo >= split_val {
                right_boxes.push(id);
            } else {
                right_boxes.push(arena.push_clamped_lo(id, split_axis, split_val));
            }
        }
    }

    let build_events = |arena: &BoxArena, boxes: &[usize]| -> Vec<Vec<SweepEvent>> {
        let mut all = Vec::with_capacity(dim);
        for axis in 0..dim {
            let mut evs = Vec::with_capacity(boxes.len() * 2);
            for &id in boxes {
                evs.push(SweepEvent {
                    coord: arena.lo(id, axis),
                    box_id: id,
                    is_open: true,
                });
                evs.push(SweepEvent {
                    coord: arena.hi(id, axis),
                    box_id: id,
                    is_open: false,
                });
            }
            evs.sort_unstable_by(SweepEvent::cmp_sweep);
            all.push(evs);
        }
        all
    };

    let mut left_ev_vecs = build_events(arena, &left_boxes);
    let mut left_ev_refs: Vec<&mut [SweepEvent]> =
        left_ev_vecs.iter_mut().map(Vec::as_mut_slice).collect();
    let saved_hi = box_hi[split_axis];
    box_hi[split_axis] = split_val;
    let left_res = verify_bsp_exact_partition_rec(
        arena,
        &mut left_boxes,
        &mut left_ev_refs,
        box_lo,
        box_hi,
        depth + 1,
        scratch,
    );
    box_hi[split_axis] = saved_hi;
    if let Err(UncertifiedReason::OverlappingOrInvalidCell) = left_res {
        arena.truncate(saved_arena_len);
        return left_res;
    }

    let mut right_ev_vecs = build_events(arena, &right_boxes);
    let mut right_ev_refs: Vec<&mut [SweepEvent]> =
        right_ev_vecs.iter_mut().map(Vec::as_mut_slice).collect();
    let saved_lo = box_lo[split_axis];
    box_lo[split_axis] = split_val;
    let right_res = verify_bsp_exact_partition_rec(
        arena,
        &mut right_boxes,
        &mut right_ev_refs,
        box_lo,
        box_hi,
        depth + 1,
        scratch,
    );
    box_lo[split_axis] = saved_lo;
    arena.truncate(saved_arena_len);

    if let Err(UncertifiedReason::OverlappingOrInvalidCell) = right_res {
        return right_res;
    }
    left_res.and(right_res)
}

/// Verify that `cells` (each already validated as non-degenerate and contained in
/// `[domain_lower, domain_upper]`) form a pairwise interior-disjoint exact covering of
/// `[domain_lower, domain_upper]` in `O(d * N log N)` time.
fn verify_exact_disjoint_box_partition(
    domain_lower: &[f64],
    domain_upper: &[f64],
    cells: &[CrownOsCell],
) -> Result<(), UncertifiedReason> {
    let dim = domain_lower.len();
    let n = cells.len();
    if n == 0 {
        return Err(UncertifiedReason::UncoveredDomainPartition);
    }

    let mut arena = BoxArena::with_capacity(dim, n);
    let mut active_boxes = Vec::with_capacity(n);
    for cell in cells {
        let id = arena.push_cell(&cell.lower, &cell.upper);
        active_boxes.push(id);
    }

    let mut box_lo: Vec<f64> = domain_lower.iter().map(|&v| normalize_zero(v)).collect();
    let mut box_hi: Vec<f64> = domain_upper.iter().map(|&v| normalize_zero(v)).collect();

    // Fast path for tiny partitions (N <= 2) without allocating sweep buffers.
    if n == 1 {
        return if arena.covers(0, &box_lo, &box_hi) {
            Ok(())
        } else {
            Err(UncertifiedReason::UncoveredDomainPartition)
        };
    }
    if n == 2 {
        if arena.overlap_strictly(0, 1) {
            return Err(UncertifiedReason::OverlappingOrInvalidCell);
        }
        return if two_boxes_cover_exact(&arena, 0, 1, &box_lo, &box_hi) {
            Ok(())
        } else {
            Err(UncertifiedReason::UncoveredDomainPartition)
        };
    }

    let mut axis_event_vecs: Vec<Vec<SweepEvent>> = Vec::with_capacity(dim);
    for axis in 0..dim {
        let mut evs = Vec::with_capacity(2 * n);
        for id in 0..n {
            evs.push(SweepEvent {
                coord: arena.lo(id, axis),
                box_id: id,
                is_open: true,
            });
            evs.push(SweepEvent {
                coord: arena.hi(id, axis),
                box_id: id,
                is_open: false,
            });
        }
        evs.sort_unstable_by(SweepEvent::cmp_sweep);
        axis_event_vecs.push(evs);
    }
    let mut axis_event_refs: Vec<&mut [SweepEvent]> =
        axis_event_vecs.iter_mut().map(Vec::as_mut_slice).collect();

    let mut scratch = BspScratch {
        side_marks: vec![0_u8; n],
        event_scratch: Vec::with_capacity(2 * n),
        box_scratch: Vec::with_capacity(n),
        node_budget: 100_000_usize.max(n.saturating_mul(8)),
    };

    verify_bsp_exact_partition_rec(
        &mut arena,
        &mut active_boxes,
        &mut axis_event_refs,
        &mut box_lo,
        &mut box_hi,
        0,
        &mut scratch,
    )
}

/// Compute outward-rounded lower and upper bounds on `int_{cell} exp(log_target(x)) dx`
/// after proving `log_target(x) <= a_k^T x + c_k` on `cell` against the verifier-trusted `target`.
fn crown_cell_mass_bounds(
    cell: &CrownOsCell,
    dim: usize,
    transcendental_env: f64,
    target: &dyn IntervalBoundTarget,
) -> Result<(f64, f64), CertVerifyError> {
    if cell.lower.len() != dim
        || cell.upper.len() != dim
        || cell.linear_slope.len() != dim
        || !cell.linear_intercept.is_finite()
        || !cell.claimed_cell_mass_upper.is_finite()
        || cell.claimed_cell_mass_upper < 0.0
    {
        return Err(CertVerifyError::new(
            UncertifiedReason::OverlappingOrInvalidCell,
        ));
    }

    let mut log_vol = Interval::point(0.0);
    let mut lin_max = Interval::point(cell.linear_intercept);

    for j in 0..dim {
        let lo = cell.lower[j];
        let hi = cell.upper[j];
        let slope = cell.linear_slope[j];
        if !lo.is_finite() || !hi.is_finite() || !slope.is_finite() || lo >= hi {
            return Err(CertVerifyError::new(
                UncertifiedReason::OverlappingOrInvalidCell,
            ));
        }
        let width = Interval::point(hi).sub(Interval::point(lo));
        if width.hi <= 0.0 {
            return Err(CertVerifyError::new(
                UncertifiedReason::OverlappingOrInvalidCell,
            ));
        }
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

        // Max of slope * x on [lo, hi] occurs at hi if slope >= 0 else lo.
        let corner = if slope >= 0.0 { hi } else { lo };
        let term = Interval::point(slope).mul(Interval::point(corner));
        lin_max = lin_max.add(term);
    }

    // Prove log_target(x) <= a_k^T x + c_k on this cell using the verifier-trusted target.
    let diff_upper = target
        .log_target_minus_affine_upper(
            &cell.lower,
            &cell.upper,
            &cell.linear_slope,
            cell.linear_intercept,
        )
        .ok_or_else(|| CertVerifyError::new(UncertifiedReason::NonFiniteInput))?;
    if !diff_upper.is_finite() || diff_upper > 0.0 {
        return Err(CertVerifyError::new(UncertifiedReason::BoundViolation));
    }

    // Sound lower enclosure of log_target(x) on this cell -> lower bound on integral mass
    // computed in log-space with outward transcendental envelope applied to BOTH bounds.
    let log_iv = target
        .log_target_interval(&cell.lower, &cell.upper)
        .ok_or_else(|| CertVerifyError::new(UncertifiedReason::NonFiniteInput))?;
    let log_mass_lo = if log_vol.lo.is_finite() {
        (log_iv.lo + log_vol.lo).next_down()
    } else {
        f64::NEG_INFINITY
    };
    let mass_lo = (Interval::exp_lower(log_mass_lo) - transcendental_env)
        .next_down()
        .max(0.0);

    // Sound upper bound on integral mass in log-space:
    // exp(max_{cell}(a_k^T x + c_k) + ln(vol(cell))) + env.
    let log_mass_hi = (lin_max.hi + log_vol.hi).next_up();
    let mass_hi = (Interval::exp_upper(log_mass_hi) + transcendental_env).next_up();
    if !mass_lo.is_finite() || !mass_hi.is_finite() {
        return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
    }
    Ok((mass_lo, mass_hi))
}

impl CrownOsVerifier {
    /// Verifier identifier stamped into minted certificates.
    pub const VERIFIER_ID: &'static str = "numenomics-core::cert::CrownOsVerifier/v2";

    /// Verify a Paper 05 `CROWN-OS*` proof artifact against a verifier-trusted `target`.
    ///
    /// Checks:
    /// 1. Target digest and proof kind match.
    /// 2. Every cell has exact dimension `dim == domain.lower.len() == domain.upper.len()`,
    ///    is contained in `domain`, and cells are pairwise disjoint.
    /// 3. Exact recursive BSP partition coverage over `domain` (no holes, no volume-sum cheating).
    /// 4. On every cell, `log_target(x) <= a_k^T x + c_k` is proven via outward-rounded interval
    ///    arithmetic against `target.target`.
    /// 5. Global `exterior_tail_ceiling >= target.target.exterior_tail_upper_bound(...)`.
    /// 6. Outward-rounded lower and upper integral bounds are enclosed by `[claimed_lower, claimed_upper]`.
    ///
    /// # Errors
    /// Returns [`CertVerifyError`] if any partition, interval, bound, or digest check fails.
    #[allow(clippy::too_many_lines)]
    pub fn verify_result(
        &self,
        artifact: &UnverifiedProofArtifact,
        target: &CrownOsTargetSpec,
    ) -> Result<VerifiedCertificate, CertVerifyError> {
        let expected_digest = target.target.target_digest();
        if artifact.target_digest != expected_digest {
            return Err(CertVerifyError::new(
                UncertifiedReason::TargetDigestMismatch,
            ));
        }
        if artifact.proof_kind != ProofKind::CrownOs {
            return Err(CertVerifyError::new(UncertifiedReason::ProofKindMismatch));
        }
        let ProofInputs::CrownOs(proof) = &artifact.proof_inputs else {
            return Err(CertVerifyError::new(UncertifiedReason::ProofKindMismatch));
        };

        if !artifact.claimed_lower.is_finite()
            || !artifact.claimed_upper.is_finite()
            || !proof.exterior_tail_ceiling.is_finite()
            || !proof.transcendental_error_envelope.is_finite()
        {
            return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
        }
        if artifact.claimed_lower > artifact.claimed_upper {
            return Err(CertVerifyError::new(
                UncertifiedReason::InvalidEndpointOrder,
            ));
        }
        if proof.exterior_tail_ceiling < 0.0 || proof.transcendental_error_envelope < 0.0 {
            return Err(CertVerifyError::new(
                UncertifiedReason::MissingAssumptions {
                    detail: "exterior_tail_ceiling and transcendental_error_envelope must be >= 0"
                        .to_owned(),
                },
            ));
        }

        let dim = target.domain_lower.len();
        if dim == 0
            || dim != target.target.dim()
            || target.domain_upper.len() != dim
            || proof.domain_lower != target.domain_lower
            || proof.domain_upper != target.domain_upper
            || proof.cells.is_empty()
        {
            return Err(CertVerifyError::new(
                UncertifiedReason::UncoveredDomainPartition,
            ));
        }

        for j in 0..dim {
            let lo = target.domain_lower[j];
            let hi = target.domain_upper[j];
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(CertVerifyError::new(
                    UncertifiedReason::UncoveredDomainPartition,
                ));
            }
        }

        // Pass 1 (O(N * d)): Validate cell geometry, finiteness, and domain containment.
        for cell in &proof.cells {
            if cell.lower.len() != dim
                || cell.upper.len() != dim
                || cell.linear_slope.len() != dim
                || !cell.linear_intercept.is_finite()
                || !cell.claimed_cell_mass_upper.is_finite()
                || cell.claimed_cell_mass_upper < 0.0
            {
                return Err(CertVerifyError::new(
                    UncertifiedReason::OverlappingOrInvalidCell,
                ));
            }
            for j in 0..dim {
                let lo = cell.lower[j];
                let hi = cell.upper[j];
                let slope = cell.linear_slope[j];
                if !lo.is_finite()
                    || !hi.is_finite()
                    || !slope.is_finite()
                    || lo >= hi
                    || lo < target.domain_lower[j]
                    || hi > target.domain_upper[j]
                {
                    return Err(CertVerifyError::new(
                        UncertifiedReason::OverlappingOrInvalidCell,
                    ));
                }
            }
        }

        // Pass 2 (O(N log N)): Unified sweep-line balanced-BSP exact disjointness + partition
        // coverage check. Immediately report OverlappingOrInvalidCell before per-cell bound
        // checks, while deferring UncoveredDomainPartition until after per-cell bound checks
        // to preserve exact original error precedence.
        let partition_uncovered = match verify_exact_disjoint_box_partition(
            &target.domain_lower,
            &target.domain_upper,
            &proof.cells,
        ) {
            Ok(()) => false,
            Err(UncertifiedReason::OverlappingOrInvalidCell) => {
                return Err(CertVerifyError::new(
                    UncertifiedReason::OverlappingOrInvalidCell,
                ));
            }
            Err(UncertifiedReason::UncoveredDomainPartition) => true,
            Err(other) => return Err(CertVerifyError::new(other)),
        };

        // Pass 3 (O(N * d)): Target-proven affine upper bounds and outward-rounded mass sums.
        let mut total_mass_lo = 0.0_f64;
        let mut total_mass_hi = 0.0_f64;

        for cell in &proof.cells {
            let (computed_cell_lower, computed_cell_upper) = crown_cell_mass_bounds(
                cell,
                dim,
                proof.transcendental_error_envelope,
                target.target.as_ref(),
            )?;

            // Claimed cell upper bound must not understate the verified outward-rounded upper bound.
            if cell.claimed_cell_mass_upper < computed_cell_upper {
                return Err(CertVerifyError::new(UncertifiedReason::BoundViolation));
            }

            total_mass_lo = (total_mass_lo + computed_cell_lower).next_down().max(0.0);
            total_mass_hi = (total_mass_hi + cell.claimed_cell_mass_upper).next_up();
        }

        if partition_uncovered {
            return Err(CertVerifyError::new(
                UncertifiedReason::UncoveredDomainPartition,
            ));
        }

        // Check global exterior tail ceiling against the verifier-trusted target.
        let required_tail = target
            .target
            .exterior_tail_upper_bound(&target.domain_lower, &target.domain_upper)
            .ok_or_else(|| {
                CertVerifyError::new(UncertifiedReason::MissingAssumptions {
                    detail: "target did not supply a finite exterior tail upper bound".to_owned(),
                })
            })?;
        if !required_tail.is_finite() || required_tail < 0.0 {
            return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
        }
        if proof.exterior_tail_ceiling < required_tail {
            return Err(CertVerifyError::new(UncertifiedReason::BoundViolation));
        }

        // Add exterior tail ceiling with outward rounding.
        let verified_upper = (total_mass_hi + proof.exterior_tail_ceiling).next_up();
        let verified_lower = total_mass_lo;
        if !verified_lower.is_finite() || !verified_upper.is_finite() {
            return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
        }
        if verified_lower > verified_upper {
            return Err(CertVerifyError::new(
                UncertifiedReason::InvalidEndpointOrder,
            ));
        }

        // Claimed interval must enclose the verified interval:
        // claimed_lower <= verified_lower AND verified_upper <= claimed_upper.
        if artifact.claimed_lower > verified_lower || verified_upper > artifact.claimed_upper {
            return Err(CertVerifyError::new(UncertifiedReason::BoundViolation));
        }

        let margin = (artifact.claimed_upper - verified_upper).max(0.0);
        Ok(VerifiedCertificate::mint(
            artifact.target_digest,
            verified_lower,
            verified_upper,
            Self::VERIFIER_ID,
            margin,
            artifact.clone(),
            CertificateSeal(()),
        ))
    }
}

impl CertificateVerifier for CrownOsVerifier {
    type TargetSpec = CrownOsTargetSpec;

    fn verify(
        &self,
        artifact: &UnverifiedProofArtifact,
        target: &Self::TargetSpec,
    ) -> GuaranteeLevel {
        match self.verify_result(artifact, target) {
            Ok(cert) => GuaranteeLevel::Certified(Box::new(cert)),
            Err(err) => GuaranteeLevel::Uncertified { reason: err.reason },
        }
    }
}

// ============================================================================
// Exact dyadic arithmetic for Paper 09 Stein-SOS dual residual verification
// ============================================================================

/// Exact dyadic rational `sign * mag * 2^exp` where `mag` is a base-`2^32` unsigned big integer.
///
/// Pure Rust, zero dependencies, portable to `wasm32`. Every finite IEEE-754 `f64` converts to an
/// exact [`Dyadic`] with zero rounding error.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Dyadic {
    neg: bool,
    /// Little-endian limbs (`u32`), normalized so no trailing zero limbs exist.
    limbs: Vec<u32>,
    /// Binary exponent.
    exp: i32,
}

impl Dyadic {
    fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
            exp: 0,
        }
    }

    fn from_u64(v: u64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let tz = v.trailing_zeros();
        let m = v >> tz;
        #[allow(clippy::cast_possible_truncation)]
        let lo = m as u32;
        let hi = (m >> 32) as u32;
        let mut limbs = vec![lo];
        if hi != 0 {
            limbs.push(hi);
        }
        #[allow(clippy::cast_possible_wrap)]
        Self {
            neg: false,
            limbs,
            exp: tz as i32,
        }
    }

    fn from_f64_exact(x: f64) -> Option<Self> {
        if !x.is_finite() {
            return None;
        }
        if x == 0.0 {
            return Some(Self::zero());
        }
        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1_u64 << 52) - 1);
        let (mantissa, exp) = if exp_bits == 0 {
            // Subnormal: value = frac * 2^(-1074)
            (frac, -1074)
        } else {
            // Normal: value = (2^52 + frac) * 2^(exp_bits - 1023 - 52)
            ((1_u64 << 52) | frac, exp_bits - 1075)
        };
        let tz = mantissa.trailing_zeros();
        let m = mantissa >> tz;
        #[allow(clippy::cast_possible_wrap)]
        let e = exp + (tz as i32);
        #[allow(clippy::cast_possible_truncation)]
        let lo = m as u32;
        let hi = (m >> 32) as u32;
        let mut limbs = vec![lo];
        if hi != 0 {
            limbs.push(hi);
        }
        Some(Self { neg, limbs, exp: e })
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.neg = false;
            self.exp = 0;
        }
    }

    fn shl_limbs(limbs: &[u32], bits: usize) -> Vec<u32> {
        if limbs.is_empty() || bits == 0 {
            return limbs.to_vec();
        }
        let word_shift = bits / 32;
        let bit_shift = bits % 32;
        let mut out = vec![0_u32; word_shift + limbs.len() + 1];
        let mut carry = 0_u64;
        for (i, &limb) in limbs.iter().enumerate() {
            let shifted = (u64::from(limb) << bit_shift) | carry;
            #[allow(clippy::cast_possible_truncation)]
            {
                out[i + word_shift] = shifted as u32;
            }
            carry = shifted >> 32;
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            out[word_shift + limbs.len()] = carry as u32;
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    fn cmp_mag(a: &[u32], b: &[u32]) -> core::cmp::Ordering {
        if a.len() != b.len() {
            return a.len().cmp(&b.len());
        }
        for i in (0..a.len()).rev() {
            if a[i] != b[i] {
                return a[i].cmp(&b[i]);
            }
        }
        core::cmp::Ordering::Equal
    }

    fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let n = a.len().max(b.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0_u64;
        for i in 0..n {
            let av = u64::from(a.get(i).copied().unwrap_or(0));
            let bv = u64::from(b.get(i).copied().unwrap_or(0));
            let s = av + bv + carry;
            #[allow(clippy::cast_possible_truncation)]
            out.push(s as u32);
            carry = s >> 32;
        }
        if carry != 0 {
            #[allow(clippy::cast_possible_truncation)]
            out.push(carry as u32);
        }
        out
    }

    /// Assumes `a >= b`.
    fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(a.len());
        let mut borrow = 0_i64;
        for (i, &a_limb) in a.iter().enumerate() {
            let av = i64::from(a_limb);
            let bv = i64::from(b.get(i).copied().unwrap_or(0));
            let mut diff = av - bv - borrow;
            if diff < 0 {
                diff += 1_i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            out.push(diff as u32);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    fn mul_exact(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0_u32; self.limbs.len() + rhs.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0_u64;
            for (j, &b) in rhs.limbs.iter().enumerate() {
                let prod = u64::from(a) * u64::from(b) + u64::from(out[i + j]) + carry;
                #[allow(clippy::cast_possible_truncation)]
                {
                    out[i + j] = prod as u32;
                }
                carry = prod >> 32;
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                out[i + rhs.limbs.len()] = carry as u32;
            }
        }
        let mut res = Self {
            neg: self.neg ^ rhs.neg,
            limbs: out,
            exp: self.exp + rhs.exp,
        };
        res.normalize();
        res
    }

    fn add_exact(&self, rhs: &Self) -> Self {
        if self.is_zero() {
            return rhs.clone();
        }
        if rhs.is_zero() {
            return self.clone();
        }
        let min_exp = self.exp.min(rhs.exp);
        #[allow(clippy::cast_sign_loss)]
        let a_shift = (self.exp - min_exp) as usize;
        #[allow(clippy::cast_sign_loss)]
        let b_shift = (rhs.exp - min_exp) as usize;
        let a = Self::shl_limbs(&self.limbs, a_shift);
        let b = Self::shl_limbs(&rhs.limbs, b_shift);

        let mut res = if self.neg == rhs.neg {
            Self {
                neg: self.neg,
                limbs: Self::add_mag(&a, &b),
                exp: min_exp,
            }
        } else {
            match Self::cmp_mag(&a, &b) {
                core::cmp::Ordering::Equal => Self::zero(),
                core::cmp::Ordering::Greater => Self {
                    neg: self.neg,
                    limbs: Self::sub_mag(&a, &b),
                    exp: min_exp,
                },
                core::cmp::Ordering::Less => Self {
                    neg: rhs.neg,
                    limbs: Self::sub_mag(&b, &a),
                    exp: min_exp,
                },
            }
        };
        res.normalize();
        res
    }

    fn sub_exact(&self, rhs: &Self) -> Self {
        let mut neg_rhs = rhs.clone();
        if !neg_rhs.is_zero() {
            neg_rhs.neg = !neg_rhs.neg;
        }
        self.add_exact(&neg_rhs)
    }

    /// Outward-rounded upper bound on `|self|` as `f64`.
    fn abs_to_f64_upper(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let k = self.limbs.len().min(3);
        let drop = self.limbs.len() - k;
        let mut val = 0.0_f64;
        for &limb in self.limbs[drop..].iter().rev() {
            val = (val * 4_294_967_296.0 + f64::from(limb)).next_up();
        }
        if self.limbs[..drop].iter().any(|&limb| limb != 0) {
            val = (val + 1.0).next_up();
        }
        let adj_exp = i64::try_from(drop)
            .unwrap_or(i64::MAX)
            .saturating_mul(32)
            .saturating_add(i64::from(self.exp));
        let scaled = ldexp_upper(val, adj_exp);
        if scaled.is_finite() {
            scaled
        } else {
            f64::INFINITY
        }
    }

    /// Outward-rounded lower bound on `|self|` as `f64`.
    fn abs_to_f64_lower(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let k = self.limbs.len().min(3);
        let drop = self.limbs.len() - k;
        let mut val = 0.0_f64;
        for &limb in self.limbs[drop..].iter().rev() {
            val = (val * 4_294_967_296.0 + f64::from(limb))
                .next_down()
                .max(0.0);
        }
        let adj_exp = i64::try_from(drop)
            .unwrap_or(i64::MAX)
            .saturating_mul(32)
            .saturating_add(i64::from(self.exp));
        let scaled = ldexp_lower(val, adj_exp);
        if scaled.is_finite() {
            scaled.max(0.0)
        } else {
            f64::INFINITY
        }
    }

    /// Outward-rounded lower bound on signed `self` as `f64`.
    fn to_f64_lower(&self) -> f64 {
        if self.is_zero() {
            0.0
        } else if self.neg {
            -self.abs_to_f64_upper()
        } else {
            self.abs_to_f64_lower()
        }
    }

    /// Outward-rounded upper bound on signed `self` as `f64`.
    fn to_f64_upper(&self) -> f64 {
        if self.is_zero() {
            0.0
        } else if self.neg {
            -self.abs_to_f64_lower()
        } else {
            self.abs_to_f64_upper()
        }
    }
}

fn ldexp_upper(mut x: f64, mut exp: i64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    if !x.is_finite() || exp > 2100 {
        return f64::INFINITY;
    }
    if exp < -2100 {
        return f64::from_bits(1);
    }
    while exp > 1000 {
        x = (x * f64::from_bits(0x7E70_0000_0000_0000)).next_up(); // 2^1000
        if !x.is_finite() {
            return f64::INFINITY;
        }
        exp -= 1000;
    }
    while exp < -1000 {
        x = (x * f64::from_bits(0x0170_0000_0000_0000)).next_up(); // 2^-1000
        exp += 1000;
    }
    #[allow(clippy::cast_possible_truncation)]
    let factor = 2.0_f64.powi(exp as i32);
    (x * factor).next_up()
}

fn ldexp_lower(mut x: f64, mut exp: i64) -> f64 {
    if x <= 0.0 || exp < -2100 {
        return 0.0;
    }
    if !x.is_finite() {
        return f64::INFINITY;
    }
    if exp > 2100 {
        return f64::MAX;
    }
    while exp > 1000 {
        x = (x * f64::from_bits(0x7E70_0000_0000_0000))
            .next_down()
            .max(0.0); // 2^1000
        exp -= 1000;
    }
    while exp < -1000 {
        x = (x * f64::from_bits(0x0170_0000_0000_0000))
            .next_down()
            .max(0.0); // 2^-1000
        if x == 0.0 {
            return 0.0;
        }
        exp += 1000;
    }
    #[allow(clippy::cast_possible_truncation)]
    let factor = 2.0_f64.powi(exp as i32);
    (x * factor).next_down().max(0.0)
}

fn poly_from_f64(coeffs: &[f64]) -> Result<Vec<Dyadic>, CertVerifyError> {
    let mut out = Vec::with_capacity(coeffs.len());
    for &c in coeffs {
        let d = Dyadic::from_f64_exact(c)
            .ok_or_else(|| CertVerifyError::new(UncertifiedReason::NonFiniteInput))?;
        out.push(d);
    }
    Ok(out)
}

fn poly_mul_exact(a: &[Dyadic], b: &[Dyadic]) -> Vec<Dyadic> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![Dyadic::zero(); a.len() + b.len() - 1];
    for (i, ai) in a.iter().enumerate() {
        if ai.is_zero() {
            continue;
        }
        for (j, bj) in b.iter().enumerate() {
            if bj.is_zero() {
                continue;
            }
            let prod = ai.mul_exact(bj);
            out[i + j] = out[i + j].add_exact(&prod);
        }
    }
    out
}

fn poly_deriv_exact(g: &[Dyadic]) -> Vec<Dyadic> {
    if g.len() <= 1 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(g.len() - 1);
    for (k, gk) in g.iter().enumerate().skip(1) {
        let factor = Dyadic::from_u64(k as u64);
        out.push(gk.mul_exact(&factor));
    }
    out
}

fn poly_add_exact(lhs: &[Dyadic], rhs: &[Dyadic]) -> Vec<Dyadic> {
    let len = lhs.len().max(rhs.len());
    let mut out = Vec::with_capacity(len);
    for k in 0..len {
        let sum = match (lhs.get(k), rhs.get(k)) {
            (Some(a), Some(b)) => a.add_exact(b),
            (Some(a), None) => a.clone(),
            (None, Some(b)) => b.clone(),
            (None, None) => Dyadic::zero(),
        };
        out.push(sum);
    }
    out
}

fn poly_sub_exact(a: &[Dyadic], b: &[Dyadic]) -> Vec<Dyadic> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let zero = Dyadic::zero();
        let av = a.get(k).unwrap_or(&zero);
        let bv = b.get(k).unwrap_or(&zero);
        out.push(av.sub_exact(bv));
    }
    out
}

/// Validate `L` is lower-triangular with non-negative diagonal and reconstruct exact
/// `s(x) = m(x)^T (L L^T) m(x)` polynomial coefficients in exact dyadic arithmetic.
fn reconstruct_sos_poly_exact(side: &SteinSosSideProof) -> Result<Vec<Dyadic>, CertVerifyError> {
    let m = side.gram_dim;
    if m == 0 || side.gram_cholesky_lower.len() != m * m {
        return Err(CertVerifyError::new(UncertifiedReason::NonPsdGramMatrix));
    }

    let mut l_dyadic = Vec::with_capacity(m * m);
    for i in 0..m {
        for j in 0..m {
            let val = side.gram_cholesky_lower[i * m + j];
            if !val.is_finite() {
                return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
            }
            if j > i && val != 0.0 {
                return Err(CertVerifyError::new(UncertifiedReason::NonPsdGramMatrix));
            }
            if i == j && val < 0.0 {
                return Err(CertVerifyError::new(UncertifiedReason::NonPsdGramMatrix));
            }
            let d = Dyadic::from_f64_exact(val)
                .ok_or_else(|| CertVerifyError::new(UncertifiedReason::NonFiniteInput))?;
            l_dyadic.push(d);
        }
    }

    let poly_len = 2 * m - 1;
    let mut recon = vec![Dyadic::zero(); poly_len];
    for i in 0..m {
        for j in 0..m {
            let k_max = i.min(j);
            let mut g_ij = Dyadic::zero();
            for k in 0..=k_max {
                let prod = l_dyadic[i * m + k].mul_exact(&l_dyadic[j * m + k]);
                g_ij = g_ij.add_exact(&prod);
            }
            recon[i + j] = recon[i + j].add_exact(&g_ij);
        }
    }
    Ok(recon)
}

/// Check non-constant (`k >= 1`) polynomial residuals against `tolerance` and optional
/// `abs_moment_bounds`, returning `(max_coeff_residual, moment_error_margin)`.
fn check_nonconstant_residuals(
    diff_poly: &[Dyadic],
    tolerance: f64,
    abs_moment_bounds: &[f64],
) -> Result<(f64, f64), CertVerifyError> {
    let mut max_res = 0.0_f64;
    let mut error_margin = 0.0_f64;

    for (k, coeff) in diff_poly.iter().enumerate().skip(1) {
        if coeff.is_zero() {
            continue;
        }
        let r_k = coeff.abs_to_f64_upper();
        if !r_k.is_finite() || r_k > tolerance {
            return Err(CertVerifyError::new(
                UncertifiedReason::ResidualExceedsMargin,
            ));
        }
        // A non-zero degree-k residual on R requires a certified moment bound M_k >= E[|X|^k].
        let m_k = abs_moment_bounds
            .get(k - 1)
            .copied()
            .ok_or_else(|| CertVerifyError::new(UncertifiedReason::ResidualExceedsMargin))?;
        if !m_k.is_finite() || m_k < 0.0 {
            return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
        }
        max_res = max_res.max(r_k);
        let contrib = (r_k * m_k).next_up();
        error_margin = (error_margin + contrib).next_up();
    }

    if !error_margin.is_finite() {
        return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
    }
    Ok((max_res, error_margin))
}

/// Verify that the Stein operator `(A g)(x) = p_1(x) g'(x) + p_0(x) g(x)` defines a strictly
/// normalizable polynomial-potential density `p(x) \propto exp((1 / p_1) * int p_0(x) dx)` on `R`
/// satisfying the boundary condition `lim_{|x|->inf} g(x) p(x) = 0` for every polynomial `g`:
/// - `p_1(x)` must be a strictly positive constant polynomial (`deg(p_1) == 0`, `p_1[0] > 0`),
/// - `p_0(x)` must have odd degree `>= 1` and strictly negative leading coefficient (`< 0.0`).
fn validate_normalizable_stein_operator(p0: &[f64], p1: &[f64]) -> Result<(), CertVerifyError> {
    if p0.is_empty() || p1.is_empty() {
        return Err(CertVerifyError::new(
            UncertifiedReason::UnnormalizableSteinOperator,
        ));
    }
    if p0.iter().any(|c| !c.is_finite()) || p1.iter().any(|c| !c.is_finite()) {
        return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
    }

    let mut deg_p1 = p1.len() - 1;
    while deg_p1 > 0 && p1[deg_p1] == 0.0 {
        deg_p1 -= 1;
    }
    if deg_p1 != 0 || p1[0] <= 0.0 {
        return Err(CertVerifyError::new(
            UncertifiedReason::UnnormalizableSteinOperator,
        ));
    }

    let mut deg_p0 = p0.len() - 1;
    while deg_p0 > 0 && p0[deg_p0] == 0.0 {
        deg_p0 -= 1;
    }
    if deg_p0 == 0 || deg_p0.is_multiple_of(2) || p0[deg_p0] >= 0.0 {
        return Err(CertVerifyError::new(
            UncertifiedReason::UnnormalizableSteinOperator,
        ));
    }
    Ok(())
}

impl SteinSosVerifier {
    /// Verifier identifier stamped into minted certificates.
    pub const VERIFIER_ID: &'static str = "numenomics-core::cert::SteinSosVerifier/v2";

    /// Verify a Paper 09 `Stein-SOS` proof artifact against `target`.
    ///
    /// Computes the certified lower and upper moment bounds **directly** from the exact-dyadic
    /// polynomial identities:
    /// - `c_lo = [h(x) - (A g_lo)(x) - m(x)^T (L_lo L_lo^T) m(x)]_0`
    /// - `c_hi = [h(x) + (A g_hi)(x) + m(x)^T (L_hi L_hi^T) m(x)]_0`
    ///
    /// Here `(A g)(x) = p_1(x) g'(x) + p_0(x) g(x)` and all non-constant (`k >= 1`) residuals
    /// are verified in exact dyadic arithmetic. Never copies artifact-chosen interval endpoints.
    ///
    /// # Errors
    /// Returns [`CertVerifyError`] if Gram reconstruction fails PSD checks, any non-constant
    /// exact-dyadic residual exceeds `tolerance` (or lacks moment bounds), or claimed endpoints
    /// do not enclose the computed `[verified_lower, verified_upper]`.
    #[allow(clippy::too_many_lines)]
    pub fn verify_result(
        &self,
        artifact: &UnverifiedProofArtifact,
        target: &SteinSosTargetSpec,
    ) -> Result<VerifiedCertificate, CertVerifyError> {
        if artifact.target_digest != target.target_digest {
            return Err(CertVerifyError::new(
                UncertifiedReason::TargetDigestMismatch,
            ));
        }
        if artifact.proof_kind != ProofKind::SteinSos {
            return Err(CertVerifyError::new(UncertifiedReason::ProofKindMismatch));
        }
        let ProofInputs::SteinSos(proof) = &artifact.proof_inputs else {
            return Err(CertVerifyError::new(UncertifiedReason::ProofKindMismatch));
        };

        if !artifact.claimed_lower.is_finite()
            || !artifact.claimed_upper.is_finite()
            || !proof.tolerance.is_finite()
            || proof.tolerance < 0.0
            || target
                .abs_moment_bounds
                .iter()
                .any(|&m| !m.is_finite() || m < 0.0)
        {
            return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
        }
        if artifact.claimed_lower > artifact.claimed_upper {
            return Err(CertVerifyError::new(
                UncertifiedReason::InvalidEndpointOrder,
            ));
        }
        if target.observable_poly.is_empty() {
            return Err(CertVerifyError::new(
                UncertifiedReason::MissingAssumptions {
                    detail: "observable_poly must be non-empty".to_owned(),
                },
            ));
        }

        // Enforce normalizable polynomial-potential target & Stein boundary condition on R.
        validate_normalizable_stein_operator(&target.stein_p0, &target.stein_p1)?;

        let h_poly = poly_from_f64(&target.observable_poly)?;
        let p0_poly = poly_from_f64(&target.stein_p0)?;
        let p1_poly = poly_from_f64(&target.stein_p1)?;

        // 1. Verify lower-bound identity: h(x) - (A g_lo)(x) - s_lo(x) = c_lo (+ residual).
        let g_lo = poly_from_f64(&proof.lower_proof.g_coeffs)?;
        let s_lo = reconstruct_sos_poly_exact(&proof.lower_proof)?;
        let ag_lo = poly_add_exact(
            &poly_mul_exact(&p1_poly, &poly_deriv_exact(&g_lo)),
            &poly_mul_exact(&p0_poly, &g_lo),
        );
        let diff_lo = poly_sub_exact(&poly_sub_exact(&h_poly, &ag_lo), &s_lo);
        let (max_res_lo, margin_lo) =
            check_nonconstant_residuals(&diff_lo, proof.tolerance, &target.abs_moment_bounds)?;
        let c_lo_raw = diff_lo.first().map_or(0.0, Dyadic::to_f64_lower);
        let verified_lower = if margin_lo > 0.0 {
            (c_lo_raw - margin_lo).next_down()
        } else {
            c_lo_raw
        };

        // 2. Verify upper-bound identity: h(x) + (A g_hi)(x) + s_hi(x) = c_hi (+ residual).
        let g_hi = poly_from_f64(&proof.upper_proof.g_coeffs)?;
        let s_hi = reconstruct_sos_poly_exact(&proof.upper_proof)?;
        let ag_hi = poly_add_exact(
            &poly_mul_exact(&p1_poly, &poly_deriv_exact(&g_hi)),
            &poly_mul_exact(&p0_poly, &g_hi),
        );
        let diff_hi = poly_add_exact(&poly_add_exact(&h_poly, &ag_hi), &s_hi);
        let (max_res_hi, margin_hi) =
            check_nonconstant_residuals(&diff_hi, proof.tolerance, &target.abs_moment_bounds)?;
        let c_hi_raw = diff_hi.first().map_or(0.0, Dyadic::to_f64_upper);
        let verified_upper = if margin_hi > 0.0 {
            (c_hi_raw + margin_hi).next_up()
        } else {
            c_hi_raw
        };

        if !verified_lower.is_finite() || !verified_upper.is_finite() {
            return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
        }
        if verified_lower > verified_upper {
            return Err(CertVerifyError::new(
                UncertifiedReason::InvalidEndpointOrder,
            ));
        }

        // Claimed endpoints must enclose the verifier-computed [verified_lower, verified_upper].
        if artifact.claimed_lower > verified_lower || verified_upper > artifact.claimed_upper {
            return Err(CertVerifyError::new(UncertifiedReason::BoundViolation));
        }

        let max_residual = max_res_lo.max(max_res_hi);
        Ok(VerifiedCertificate::mint(
            artifact.target_digest,
            verified_lower,
            verified_upper,
            Self::VERIFIER_ID,
            max_residual,
            artifact.clone(),
            CertificateSeal(()),
        ))
    }
}

impl CertificateVerifier for SteinSosVerifier {
    type TargetSpec = SteinSosTargetSpec;

    fn verify(
        &self,
        artifact: &UnverifiedProofArtifact,
        target: &Self::TargetSpec,
    ) -> GuaranteeLevel {
        match self.verify_result(artifact, target) {
            Ok(cert) => GuaranteeLevel::Certified(Box::new(cert)),
            Err(err) => GuaranteeLevel::Uncertified { reason: err.reason },
        }
    }
}

/// Unified entry point in `numenomics_core::cert` dispatching `artifact` to [`CrownOsVerifier`]
/// or [`SteinSosVerifier`] against `target`.
///
/// # Errors
/// Returns [`CertVerifyError`] if verification fails for any reason.
pub fn verify_proof_artifact(
    artifact: &UnverifiedProofArtifact,
    target: &VerificationTarget<'_>,
) -> Result<VerifiedCertificate, CertVerifyError> {
    match target {
        VerificationTarget::CrownOs(spec) => CrownOsVerifier.verify_result(artifact, spec),
        VerificationTarget::SteinSos(spec) => SteinSosVerifier.verify_result(artifact, spec),
    }
}

/// Convenience wrapper returning [`GuaranteeLevel::Certified`] on success or
/// [`GuaranteeLevel::Uncertified`] on failure.
#[must_use]
pub fn verify_to_guarantee(
    artifact: &UnverifiedProofArtifact,
    target: &VerificationTarget<'_>,
) -> GuaranteeLevel {
    match verify_proof_artifact(artifact, target) {
        Ok(cert) => GuaranteeLevel::Certified(Box::new(cert)),
        Err(err) => GuaranteeLevel::Uncertified { reason: err.reason },
    }
}

// ============================================================================
// Zero-dependency pure-Rust FIPS 180-4 SHA-256 helper
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

#[allow(clippy::many_single_char_names)]
fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0_u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

fn sha256_bytes(mut data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);

    while data.len() >= 64 {
        let mut blk = [0_u8; 64];
        blk.copy_from_slice(&data[..64]);
        sha256_compress(&mut state, &blk);
        data = &data[64..];
    }

    let mut block = [0_u8; 64];
    block[..data.len()].copy_from_slice(data);
    block[data.len()] = 0x80;
    if data.len() + 1 > 56 {
        sha256_compress(&mut state, &block);
        block = [0_u8; 64];
    }
    block[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &block);

    let mut out = [0_u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[4 * i..4 * (i + 1)].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dyadic_wide_mantissa_bounds_do_not_overflow() {
        // 40-limb (1280-bit) Dyadic representing 1.0 + 2^-1200 + 2^-1248:
        // top limb 1 at index 39 => 2^(39*32 - 1248) = 1.0;
        // low limb 1 at index 0 => 2^-1248, plus (1 << 16) at index 1 => 2^-1200.
        let mut limbs = vec![0_u32; 40];
        limbs[0] = 1;
        limbs[1] = 1 << 16;
        limbs[39] = 1;
        let d = Dyadic {
            neg: false,
            limbs,
            exp: -1248,
        };
        let lo = d.abs_to_f64_lower();
        let hi = d.abs_to_f64_upper();
        assert!(
            lo.is_finite() && (0.999..=1.0).contains(&lo),
            "expected lower bound in [0.999, 1.0], got {lo}"
        );
        assert!(
            hi.is_finite() && (1.0..=1.001).contains(&hi),
            "expected upper bound in [1.0, 1.001], got {hi}"
        );
        assert!(lo <= hi);

        // Extreme negative exponent: lower -> 0.0, nonzero upper -> smallest positive subnormal.
        let tiny = Dyadic {
            neg: false,
            limbs: vec![1],
            exp: -3000,
        };
        assert_eq!(tiny.abs_to_f64_lower().to_bits(), 0.0_f64.to_bits());
        assert_eq!(tiny.abs_to_f64_upper().to_bits(), 1_u64);

        // Extreme positive exponent: lower -> f64::MAX, upper -> f64::INFINITY.
        let huge = Dyadic {
            neg: false,
            limbs: vec![1],
            exp: 3000,
        };
        assert_eq!(huge.abs_to_f64_lower().to_bits(), f64::MAX.to_bits());
        assert!(huge.abs_to_f64_upper().is_infinite());
    }

    #[test]
    fn sha256_bytes_matches_nist_vectors() {
        let empty = sha256_bytes(b"");
        assert_eq!(
            empty,
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
                0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
                0x78, 0x52, 0xb8, 0x55,
            ]
        );
        let abc = sha256_bytes(b"abc");
        assert_eq!(
            abc,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }

    #[test]
    fn interval_transcendentals_propagate_positive_and_negative_nan() {
        let neg_nan = f64::from_bits(f64::NAN.to_bits() | (1_u64 << 63));
        assert!(neg_nan.is_nan() && neg_nan.is_sign_negative());

        for nan in [f64::NAN, -f64::NAN, neg_nan] {
            assert!(Interval::exp_lower(nan).is_nan());
            assert!(Interval::exp_upper(nan).is_nan());
            assert!(Interval::ln_lower(nan).is_nan());
            assert!(Interval::ln_upper(nan).is_nan());
        }

        // Preserve existing infinity semantics.
        assert_eq!(Interval::exp_lower(f64::NEG_INFINITY), 0.0);
        assert_eq!(Interval::exp_upper(f64::NEG_INFINITY), 0.0);
        assert_eq!(Interval::exp_lower(f64::INFINITY), f64::INFINITY);
        assert_eq!(Interval::exp_upper(f64::INFINITY), f64::INFINITY);
        assert_eq!(Interval::ln_lower(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(Interval::ln_upper(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(Interval::ln_upper(f64::INFINITY), f64::INFINITY);
    }
}
