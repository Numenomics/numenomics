//! Sealed independent certificate verification (Layer 0 — pure Rust, BLAS-free, WASM-clean).
//!
//! Co-locates the module-private [`CertificateSeal`], serializable [`UnverifiedProofArtifact`],
//! sealed [`VerifiedCertificate`] (NO `Deserialize`, ZERO public constructor), [`GuaranteeLevel`],
//! and the pure-Rust independent verifiers [`CrownOsVerifier`] (Paper 05) and
//! [`SteinSosVerifier`] (Paper 09).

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

/// Single box cell in a CROWN-OS* domain partition (Paper 05).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrownOsCell {
    /// Lower coordinates of the box cell in `R^d`.
    pub lower: Vec<f64>,
    /// Upper coordinates of the box cell in `R^d`.
    pub upper: Vec<f64>,
    /// Linear upper-bound slope vector `a` on the cell (`a^T x + b` bounds target density/mass integrand).
    pub linear_slope: Vec<f64>,
    /// Linear upper-bound intercept `b` on the cell.
    pub linear_intercept: f64,
    /// Claimed upper bound on the integral mass over this cell.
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
    /// Justified global exterior tail ceiling on `R^d \ B`.
    pub exterior_tail_ceiling: f64,
    /// Non-negative certified transcendental error envelope added outward per cell.
    pub transcendental_error_envelope: f64,
}

/// Untrusted proof artifact for Paper 09 (`Stein-SOS`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SteinSosProofArtifact {
    /// Monomial basis size `m` (so `G` is `m x m` and reconstructed polynomial has degree `2*(m-1)`).
    pub gram_dim: usize,
    /// Row-major `gram_dim x gram_dim` lower-triangular Cholesky factor `L` such that `G = L * L^T`.
    pub gram_cholesky_lower: Vec<f64>,
    /// Claimed SOS polynomial coefficients `c_k = sum_{i+j=k} G_{ij}` (length `2 * gram_dim - 1`).
    pub dual_poly_coeffs: Vec<f64>,
    /// Certified maximum allowed `L_inf` residual between reconstructed `G` polynomial and target polynomial.
    pub tolerance: f64,
    /// Certified lower moment bound offset (outward-rounded).
    pub verified_lower_candidate: f64,
    /// Certified upper moment bound offset (outward-rounded).
    pub verified_upper_candidate: f64,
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
    /// A box cell is degenerate, lies outside the domain, or overlaps another cell.
    OverlappingOrInvalidCell,
    /// Computed outward-rounded bound violates the claimed upper/lower bound.
    BoundViolation,
    /// Gram factor is malformed, non-lower-triangular, or fails PSD check.
    NonPsdGramMatrix,
    /// Exact-dyadic dual polynomial residual exceeds the certified tolerance.
    ResidualExceedsMargin,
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

/// Target specification supplied to [`CrownOsVerifier`].
#[derive(Clone, Debug, PartialEq)]
pub struct CrownOsTargetSpec {
    /// Expected 32-byte target digest.
    pub target_digest: [u8; 32],
    /// Expected domain box lower corner.
    pub domain_lower: Vec<f64>,
    /// Expected domain box upper corner.
    pub domain_upper: Vec<f64>,
    /// Known lower bound on total mass (e.g. `0.0`).
    pub min_mass_lower: f64,
}

/// Target specification supplied to [`SteinSosVerifier`].
#[derive(Clone, Debug, PartialEq)]
pub struct SteinSosTargetSpec {
    /// Expected 32-byte target digest.
    pub target_digest: [u8; 32],
    /// Target polynomial coefficients that the SOS Gram form `m(x)^T G m(x)` must match.
    pub target_poly_coeffs: Vec<f64>,
}

/// Unified target specification for [`verify_proof_artifact`].
#[derive(Clone, Debug, PartialEq)]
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
// Outward-rounded interval helpers (pure Rust, using IEEE-754 next_down/next_up)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    #[inline]
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            lo: (self.lo + rhs.lo).next_down(),
            hi: (self.hi + rhs.hi).next_up(),
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            lo: (self.lo - rhs.hi).next_down(),
            hi: (self.hi - rhs.lo).next_up(),
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let p1 = self.lo * rhs.lo;
        let p2 = self.lo * rhs.hi;
        let p3 = self.hi * rhs.lo;
        let p4 = self.hi * rhs.hi;
        let lo = p1.min(p2).min(p3).min(p4).next_down();
        let hi = p1.max(p2).max(p3).max(p4).next_up();
        Self { lo, hi }
    }
}

/// Compute an outward-rounded upper bound on the integral of `max(0, a^T x + b)` over `[lo, hi]`.
///
/// Using linear upper bound `u_max = max_{x in box} (a^T x + b)` (outward-rounded up)
/// multiplied by outward-rounded box volume, plus `transcendental_error_envelope`.
fn crown_cell_mass_upper_bound(
    cell: &CrownOsCell,
    transcendental_env: f64,
) -> Result<(Interval, f64), CertVerifyError> {
    let dim = cell.lower.len();
    if dim == 0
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

    let mut vol = Interval::point(1.0);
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
        if width.lo < 0.0 {
            return Err(CertVerifyError::new(
                UncertifiedReason::OverlappingOrInvalidCell,
            ));
        }
        vol = vol.mul(width);

        // Max of slope * x on [lo, hi] occurs at hi if slope >= 0 else lo.
        let corner = if slope >= 0.0 { hi } else { lo };
        let term = Interval::point(slope).mul(Interval::point(corner));
        lin_max = lin_max.add(term);
    }

    let density_hi = lin_max.hi.max(0.0);
    let mass_hi = (density_hi * vol.hi).next_up();
    let mass_hi = (mass_hi + transcendental_env).next_up();
    if !mass_hi.is_finite() {
        return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
    }
    Ok((vol, mass_hi))
}

fn boxes_overlap_strictly(a_lo: &[f64], a_hi: &[f64], b_lo: &[f64], b_hi: &[f64]) -> bool {
    for j in 0..a_lo.len() {
        let overlap_lo = a_lo[j].max(b_lo[j]);
        let overlap_hi = a_hi[j].min(b_hi[j]);
        if overlap_lo >= overlap_hi {
            return false;
        }
    }
    true
}

impl CrownOsVerifier {
    /// Verifier identifier stamped into minted certificates.
    pub const VERIFIER_ID: &'static str = "numenomics-core::cert::CrownOsVerifier/v1";

    /// Verify a Paper 05 `CROWN-OS*` proof artifact against `target`.
    ///
    /// # Errors
    /// Returns [`CertVerifyError`] if any partition, interval, bound, or digest check fails.
    #[allow(clippy::too_many_lines)]
    pub fn verify_result(
        &self,
        artifact: &UnverifiedProofArtifact,
        target: &CrownOsTargetSpec,
    ) -> Result<VerifiedCertificate, CertVerifyError> {
        if artifact.target_digest != target.target_digest {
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
            || !target.min_mass_lower.is_finite()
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
            || target.domain_upper.len() != dim
            || proof.domain_lower != target.domain_lower
            || proof.domain_upper != target.domain_upper
            || proof.cells.is_empty()
        {
            return Err(CertVerifyError::new(
                UncertifiedReason::UncoveredDomainPartition,
            ));
        }

        // Compute outward-rounded enclosure of the target domain box volume.
        let mut domain_vol = Interval::point(1.0);
        for j in 0..dim {
            let lo = target.domain_lower[j];
            let hi = target.domain_upper[j];
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(CertVerifyError::new(
                    UncertifiedReason::UncoveredDomainPartition,
                ));
            }
            domain_vol = domain_vol.mul(Interval::point(hi).sub(Interval::point(lo)));
        }

        // Check every cell lies inside the domain, cells are pairwise disjoint, and accumulate
        // both total covered volume and outward-rounded mass upper bound.
        let mut covered_vol = Interval::point(0.0);
        let mut total_mass_hi = 0.0_f64;

        for (i, cell) in proof.cells.iter().enumerate() {
            let (cell_vol, computed_cell_upper) =
                crown_cell_mass_upper_bound(cell, proof.transcendental_error_envelope)?;

            // Check containment in domain box.
            for j in 0..dim {
                if cell.lower[j] < target.domain_lower[j] || cell.upper[j] > target.domain_upper[j]
                {
                    return Err(CertVerifyError::new(
                        UncertifiedReason::OverlappingOrInvalidCell,
                    ));
                }
            }

            // Check pairwise disjointness with earlier cells.
            for prev in &proof.cells[..i] {
                if boxes_overlap_strictly(&prev.lower, &prev.upper, &cell.lower, &cell.upper) {
                    return Err(CertVerifyError::new(
                        UncertifiedReason::OverlappingOrInvalidCell,
                    ));
                }
            }

            // Claimed cell upper bound must not understate the verified outward-rounded upper bound.
            if cell.claimed_cell_mass_upper < computed_cell_upper {
                return Err(CertVerifyError::new(UncertifiedReason::BoundViolation));
            }

            covered_vol = covered_vol.add(cell_vol);
            total_mass_hi = (total_mass_hi + cell.claimed_cell_mass_upper).next_up();
        }

        // Disjoint cells inside domain B cover B iff sum(vol(cell)) == vol(B).
        // With outward-rounded intervals, require covered_vol.hi >= domain_vol.lo AND
        // covered_vol.lo <= domain_vol.hi, and additionally require covered_vol.hi >= domain_vol.lo
        // with tight gap (if a cell is missing, covered_vol.hi < domain_vol.lo!).
        if covered_vol.hi < domain_vol.lo || covered_vol.lo > domain_vol.hi {
            return Err(CertVerifyError::new(
                UncertifiedReason::UncoveredDomainPartition,
            ));
        }

        // Add exterior tail ceiling with outward rounding.
        let verified_upper = (total_mass_hi + proof.exterior_tail_ceiling).next_up();
        let verified_lower = target.min_mass_lower;
        if !verified_upper.is_finite() {
            return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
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
/// Pure Rust, zero dependencies, WASM-clean. Every finite IEEE-754 `f64` converts to an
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
    #[allow(clippy::cast_precision_loss)]
    fn abs_to_f64_upper(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        // Convert top limbs to f64 and round upward.
        let mut val = 0.0_f64;
        for &limb in self.limbs.iter().rev() {
            val = (val * 4_294_967_296.0 + f64::from(limb)).next_up();
        }
        let scaled = ldexp_upper(val, self.exp);
        if scaled.is_finite() {
            scaled
        } else {
            f64::INFINITY
        }
    }
}

fn ldexp_upper(mut x: f64, mut exp: i32) -> f64 {
    while exp > 1000 {
        x = (x * f64::from_bits(0x7E70_0000_0000_0000)).next_up(); // 2^1000
        exp -= 1000;
    }
    while exp < -1000 {
        x = (x * f64::from_bits(0x0170_0000_0000_0000)).next_up(); // 2^-1000
        exp += 1000;
    }
    let factor = 2.0_f64.powi(exp);
    (x * factor).next_up()
}

impl SteinSosVerifier {
    /// Verifier identifier stamped into minted certificates.
    pub const VERIFIER_ID: &'static str = "numenomics-core::cert::SteinSosVerifier/v1";

    /// Verify a Paper 09 `Stein-SOS` proof artifact against `target`.
    ///
    /// Reconstructs the PSD Gram matrix `G = L * L^T` in **exact dyadic arithmetic**,
    /// computes the exact polynomial coefficients `c_k = sum_{i+j=k} G_{ij}`, and checks
    /// that the `L_inf` dual residual against both `dual_poly_coeffs` and `target.target_poly_coeffs`
    /// is within `proof.tolerance`, and that claimed moment bounds enclose the verified interval.
    ///
    /// # Errors
    /// Returns [`CertVerifyError`] if Gram reconstruction fails PSD checks, the exact-dyadic
    /// residual exceeds `tolerance`, or endpoints/digests mismatch.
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
            || !proof.verified_lower_candidate.is_finite()
            || !proof.verified_upper_candidate.is_finite()
            || proof.tolerance < 0.0
        {
            return Err(CertVerifyError::new(UncertifiedReason::NonFiniteInput));
        }
        if artifact.claimed_lower > artifact.claimed_upper
            || proof.verified_lower_candidate > proof.verified_upper_candidate
        {
            return Err(CertVerifyError::new(
                UncertifiedReason::InvalidEndpointOrder,
            ));
        }

        let m = proof.gram_dim;
        if m == 0 || proof.gram_cholesky_lower.len() != m * m {
            return Err(CertVerifyError::new(UncertifiedReason::NonPsdGramMatrix));
        }
        let poly_len = 2 * m - 1;
        if proof.dual_poly_coeffs.len() != poly_len || target.target_poly_coeffs.len() != poly_len {
            return Err(CertVerifyError::new(
                UncertifiedReason::ResidualExceedsMargin,
            ));
        }

        // Validate lower-triangular structure of L and non-negative diagonal (PSD factor).
        let mut l_dyadic = Vec::with_capacity(m * m);
        for i in 0..m {
            for j in 0..m {
                let val = proof.gram_cholesky_lower[i * m + j];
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

        // Reconstruct G = L * L^T and accumulate polynomial coefficients c_k = sum_{i+j=k} G_{ij}
        // in exact dyadic arithmetic.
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

        // Compute exact L_inf residual against both claimed dual_poly_coeffs and target_poly_coeffs.
        let mut max_residual = 0.0_f64;
        for (idx, r_dyadic) in recon.iter().enumerate() {
            let dual_d = Dyadic::from_f64_exact(proof.dual_poly_coeffs[idx])
                .ok_or_else(|| CertVerifyError::new(UncertifiedReason::NonFiniteInput))?;
            let target_d = Dyadic::from_f64_exact(target.target_poly_coeffs[idx])
                .ok_or_else(|| CertVerifyError::new(UncertifiedReason::NonFiniteInput))?;

            let diff_dual = r_dyadic.sub_exact(&dual_d).abs_to_f64_upper();
            let diff_target = r_dyadic.sub_exact(&target_d).abs_to_f64_upper();
            max_residual = max_residual.max(diff_dual).max(diff_target);
        }

        if max_residual > proof.tolerance {
            return Err(CertVerifyError::new(
                UncertifiedReason::ResidualExceedsMargin,
            ));
        }

        // Outward-round moment endpoints by the verified residual margin.
        let verified_lower = (proof.verified_lower_candidate - max_residual).next_down();
        let verified_upper = (proof.verified_upper_candidate + max_residual).next_up();

        // Claimed endpoints must lie outward of (enclose) the verified endpoints.
        if artifact.claimed_lower > verified_lower || verified_upper > artifact.claimed_upper {
            return Err(CertVerifyError::new(UncertifiedReason::BoundViolation));
        }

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
