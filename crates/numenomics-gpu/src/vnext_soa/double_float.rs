//! Dekker double-float (`vec2<f32>`) arithmetic and zero-magic-number precision gate.

use core::ops::{Add, Div, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

use super::F32_UNIT_ROUNDOFF;

// ============================================================================
// 3. Dekker Double-Float (`vec2<f32>`) & Zero-Magic-Number Precision Gate
// ============================================================================

/// Portable Dekker double-float (`hi + lo` of two IEEE-754 `f32` values, ~48-bit significand,
/// `<= 1e-14` relative error vs `f64`).
///
/// Mirrors the WGSL `vec2<f32>` double-float arithmetic in [`PERSISTENT_CHEES_HMC_SOA_WGSL`],
/// enabling exact Hamiltonian Metropolis–Hastings energy verification even on GPUs and
/// WebGPU adapters without `SHADER_F64`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DoubleFloat {
    /// Leading `f32` component.
    pub hi: f32,
    /// Trailing error-compensation `f32` component (`|lo| <= 0.5 * ulp(hi)`).
    pub lo: f32,
}

impl DoubleFloat {
    /// Zero in double-float representation.
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    /// Construct a [`DoubleFloat`] from an `f64` by splitting into `hi + lo`.
    ///
    /// Note: [`DoubleFloat`] (`f32` + `f32`) carries 48 bits of significand precision (`24 + 24`),
    /// so `from_f64` truncates the trailing 5 bits of a 53-bit `f64` input. Host CPU code with
    /// native `f64` values should compute directly in `f64`; [`DoubleFloat`] is intended for
    /// `f32`-only WGSL shaders and double-float unit tests.
    #[inline]
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_f64(x: f64) -> Self {
        let hi = x as f32;
        let lo = (x - f64::from(hi)) as f32;
        Self { hi, lo }
    }

    /// Construct a [`DoubleFloat`] from an exact `f32`.
    #[inline]
    #[must_use]
    pub const fn from_f32(x: f32) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    /// Convert back to `f64` (`f64::from(hi) + f64::from(lo)`).
    #[inline]
    #[must_use]
    pub fn to_f64(self) -> f64 {
        f64::from(self.hi) + f64::from(self.lo)
    }

    /// Dekker fast two-sum (assumes `|a| >= |b|`).
    #[inline]
    #[must_use]
    pub fn quick_two_sum(a: f32, b: f32) -> Self {
        let s = a + b;
        let e = b - (s - a);
        Self { hi: s, lo: e }
    }

    /// Knuth error-free two-sum (no magnitude assumption).
    #[inline]
    #[must_use]
    pub fn two_sum(lhs: f32, rhs: f32) -> Self {
        let sum = lhs + rhs;
        let virt = sum - lhs;
        let err = (lhs - (sum - virt)) + (rhs - virt);
        Self { hi: sum, lo: err }
    }

    /// Veltkamp 12-bit split of an `f32` (`4097 = 2^12 + 1`) for FMA-free exact `two_prod`,
    /// bit-compatible with portable WGSL shaders.
    #[inline]
    #[must_use]
    fn split_f32(a: f32) -> (f32, f32) {
        const SPLIT: f32 = 4097.0;
        let c = SPLIT * a;
        let a_hi = c - (c - a);
        let a_lo = a - a_hi;
        (a_hi, a_lo)
    }

    /// Exact error-free product of two `f32` values using Veltkamp-Dekker splitting.
    #[inline]
    #[must_use]
    pub fn two_prod(lhs: f32, rhs: f32) -> Self {
        let prod = lhs * rhs;
        // A split can overflow even for a finite product. Scale the
        // larger operand *and the rounded product* by an exact power of
        // two. Undo the scaling only on the residual: the rounded high
        // half of MAX itself would overflow when scaled back.
        let (mut a, mut b) = (lhs, rhs);
        let mut scale = 1.0;
        if lhs.abs().max(rhs.abs()) >= f32::MAX / 4097.0 || prod.abs() > f32::MAX / 2.0 {
            scale = 8192.0;
            if lhs.abs() >= rhs.abs() {
                a /= scale;
            } else {
                b /= scale;
            }
        }
        let (a_hi, a_lo) = Self::split_f32(a);
        let (b_hi, b_lo) = Self::split_f32(b);
        let err = ((a_hi * b_hi - prod / scale) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
        Self {
            hi: prod,
            lo: err * scale,
        }
    }

    /// Dekker double-float strict comparison `self < rhs` mirroring WGSL `df_lt`.
    #[inline]
    #[must_use]
    pub fn lt(self, rhs: Self) -> bool {
        let d = self - rhs;
        d.hi < 0.0 || (d.hi == 0.0 && d.lo < 0.0)
    }
}

impl Neg for DoubleFloat {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Add for DoubleFloat {
    type Output = Self;

    /// Dekker double-float addition (`|a| >= |b|` precondition on internal `quick_two_sum`).
    ///
    /// `two_sum(self.hi, rhs.hi)` guarantees `|sum.hi| >= |sum.lo|`, and the trailing
    /// `quick_two_sum` steps carry an `O(2^-48)` error bound when `sum.lo + tail.hi` approaches
    /// cancellation or violates `|a| >= |b|` before renormalization.
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let sum = Self::two_sum(self.hi, rhs.hi);
        let tail = Self::two_sum(self.lo, rhs.lo);
        let mid = Self::quick_two_sum(sum.hi, sum.lo + tail.hi);
        Self::quick_two_sum(mid.hi, mid.lo + tail.lo)
    }
}

impl Sub for DoubleFloat {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for DoubleFloat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let prod = Self::two_prod(self.hi, rhs.hi);
        let err = prod.lo + (self.hi * rhs.lo + self.lo * rhs.hi);
        Self::quick_two_sum(prod.hi, err)
    }
}

impl Div for DoubleFloat {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q1 = self.hi / rhs.hi;
        let r1 = self - rhs * Self::from_f32(q1);
        let q2 = r1.hi / rhs.hi;
        let r2 = r1 - rhs * Self::from_f32(q2);
        let q3 = r2.hi / rhs.hi;
        let lead = Self::quick_two_sum(q1, q2);
        lead + Self::from_f32(q3)
    }
}

/// Zero-magic-number §4 law gating mixed-precision `f32` inner leapfrog forces.
///
/// Allows `f32` forces **if and only if** the predicted roundoff energy error is strictly
/// smaller than the tuned integrator energy error (`pred_roundoff_err < integrator_err`).
/// Hamiltonian Metropolis–Hastings verification always stays in `f64` or [`DoubleFloat`].
#[inline]
#[must_use]
pub fn allow_f32_forces(pred_roundoff_err: f64, integrator_err: f64) -> bool {
    pred_roundoff_err.is_finite()
        && integrator_err.is_finite()
        && pred_roundoff_err >= 0.0
        && integrator_err > 0.0
        && pred_roundoff_err < integrator_err
}

/// Predict Hamiltonian energy roundoff error from using `f32` forces over `n_leapfrog`
/// steps of size `step_size` in `dim` dimensions with RMS gradient norm `grad_rms`.
///
/// Formula: `u_f32 * sqrt(dim) * sqrt(n_leapfrog) * step_size * grad_rms`.
#[inline]
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn estimate_f32_roundoff_energy_err(
    dim: usize,
    n_leapfrog: usize,
    step_size: f64,
    grad_rms: f64,
) -> f64 {
    F32_UNIT_ROUNDOFF
        * (dim as f64).sqrt()
        * (n_leapfrog as f64).sqrt()
        * step_size.abs()
        * grad_rms.abs()
}

/// Precision policy for inner leapfrog force evaluation in [`run_persistent_chees_hmc_soa`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ForcePrecisionMode {
    /// Full `f64` forces and `f64` Hamiltonian Metropolis–Hastings verification.
    Fp64,
    /// `f32` inner leapfrog forces + Dekker [`DoubleFloat`] Hamiltonian MH verification.
    MixedFp32ForcesDoubleFloatMh,
    /// Automatic §4 zero-magic-number gate: uses `f32` forces iff
    /// [`allow_f32_forces`]`(pred_roundoff_err, integrator_err_budget)` is true.
    Auto {
        /// Tuned symplectic integrator energy error budget `E[|Delta H_integrator|]`.
        integrator_err_budget: f64,
    },
}
