//! Sound outward-rounded interval arithmetic, ULP-safe transcendental functions,
//! 2nd-order Taylor enclosures, exact 1D Gaussian/tilted cell integrals, and
//! exact truncated-normal / tilted-uniform cell sampling.
//!
//! Fixes `crown_os.rs`'s loose corner-ceiling bug by computing exact closed-form
//! 1D `erf` / tilted-Gaussian / tilted-uniform integrals for **both** lower and upper
//! cell mass bounds.

use numenomics_core::rng::Substream;
use serde::{Deserialize, Serialize};

/// Conservative ULP safety margin applied outward to platform `f64::exp` and `f64::ln`.
const TRANSCENDENTAL_ULP_MARGIN: u32 = 8;

/// Conservative ULP safety margin applied outward to pure-Rust `erf` / `erfc`.
const ERF_ULP_MARGIN: u32 = 32;

/// `1 / sqrt(2 * pi)` in `f64`.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// `1 / sqrt(2)` in `f64`.
const FRAC_1_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;

/// `0.5 * ln(2 * pi)` in `f64` (nearest IEEE-754 double `0x3fed67f1c864beb5`, matching `numenomics-ir`).
pub const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

/// 1-ULP outward-rounded enclosure of `0.5 * ln(2 * pi)` (`F-6` & `F-7`).
pub const HALF_LN_2PI_IV: Interval = Interval {
    lo: 0.918_938_533_204_672_7,
    hi: 0.918_938_533_204_672_8,
};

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

/// Outward-rounded closed IEEE-754 interval `[lo, hi]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    /// Guaranteed lower bound.
    pub lo: f64,
    /// Guaranteed upper bound.
    pub hi: f64,
}

impl From<numenomics_core::cert::Interval> for Interval {
    #[inline]
    fn from(iv: numenomics_core::cert::Interval) -> Self {
        Self {
            lo: iv.lo,
            hi: iv.hi,
        }
    }
}

impl From<Interval> for numenomics_core::cert::Interval {
    #[inline]
    fn from(iv: Interval) -> Self {
        Self {
            lo: iv.lo,
            hi: iv.hi,
        }
    }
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

    /// Interval width `hi - lo` (rounded upward).
    #[inline]
    #[must_use]
    pub fn width(self) -> f64 {
        (self.hi - self.lo).next_up().max(0.0)
    }

    /// Interval midpoint.
    #[inline]
    #[must_use]
    pub fn midpoint(self) -> f64 {
        f64::midpoint(self.lo, self.hi)
    }

    /// Returns `true` if `x` is contained in `[lo, hi]`.
    #[inline]
    #[must_use]
    pub fn contains(self, x: f64) -> bool {
        x >= self.lo && x <= self.hi
    }

    /// Returns `true` if both endpoints are finite and `lo <= hi`.
    #[inline]
    #[must_use]
    pub fn is_valid_finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }

    /// Tightest interval containing both `self` and `rhs`.
    #[inline]
    #[must_use]
    pub fn hull(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.min(rhs.lo),
            hi: self.hi.max(rhs.hi),
        }
    }

    /// Outward-rounded interval addition.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            lo: (self.lo + rhs.lo).next_down(),
            hi: (self.hi + rhs.hi).next_up(),
        }
    }

    /// Outward-rounded interval subtraction.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            lo: (self.lo - rhs.hi).next_down(),
            hi: (self.hi - rhs.lo).next_up(),
        }
    }

    /// Exact interval negation.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }

    /// Outward-rounded interval multiplication.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        let p1 = self.lo * rhs.lo;
        let p2 = self.lo * rhs.hi;
        let p3 = self.hi * rhs.lo;
        let p4 = self.hi * rhs.hi;
        let lo = p1.min(p2).min(p3).min(p4).next_down();
        let hi = p1.max(p2).max(p3).max(p4).next_up();
        Self { lo, hi }
    }

    /// Outward-rounded interval division `self / rhs`.
    ///
    /// Returns `None` if `0.0` lies inside `rhs`.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn div(self, rhs: Self) -> Option<Self> {
        if rhs.lo <= 0.0 && rhs.hi >= 0.0 {
            return None;
        }
        let inv_lo = (1.0 / rhs.hi).next_down();
        let inv_hi = (1.0 / rhs.lo).next_up();
        Some(self.mul(Self {
            lo: inv_lo,
            hi: inv_hi,
        }))
    }

    /// Outward-rounded interval square `[min x^2, max x^2]`.
    #[inline]
    #[must_use]
    pub fn sq(self) -> Self {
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

    /// Outward-rounded interval square root for `self.lo >= 0.0`.
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Option<Self> {
        if self.lo < 0.0 {
            return None;
        }
        let lo = if self.lo == 0.0 {
            0.0
        } else {
            self.lo.sqrt().next_down().max(0.0)
        };
        let hi = self.hi.sqrt().next_up();
        Some(Self { lo, hi })
    }

    /// Outward-rounded interval absolute value `|x|`.
    #[inline]
    #[must_use]
    pub fn abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            self.neg()
        } else {
            Self {
                lo: 0.0,
                hi: (-self.lo).max(self.hi),
            }
        }
    }

    /// Conservative outward-rounded lower bound on `exp(x)`.
    #[inline]
    #[must_use]
    pub fn exp_lower(x: f64) -> f64 {
        if !x.is_finite() {
            return if x.is_sign_negative() {
                0.0
            } else {
                f64::INFINITY
            };
        }
        step_down_ulps(x.exp(), TRANSCENDENTAL_ULP_MARGIN).max(0.0)
    }

    /// Conservative outward-rounded upper bound on `exp(x)`.
    #[inline]
    #[must_use]
    pub fn exp_upper(x: f64) -> f64 {
        if !x.is_finite() {
            return if x.is_sign_negative() {
                0.0
            } else {
                f64::INFINITY
            };
        }
        step_up_ulps(x.exp(), TRANSCENDENTAL_ULP_MARGIN)
    }

    /// Outward-rounded `exp(self)`.
    #[inline]
    #[must_use]
    pub fn exp(self) -> Self {
        Self {
            lo: Self::exp_lower(self.lo),
            hi: Self::exp_upper(self.hi),
        }
    }

    /// Conservative outward-rounded lower bound on `ln(x)` for `x > 0`.
    #[inline]
    #[must_use]
    pub fn ln_lower(x: f64) -> f64 {
        if !x.is_finite() || x <= 0.0 {
            return f64::NEG_INFINITY;
        }
        step_down_ulps(x.ln(), TRANSCENDENTAL_ULP_MARGIN)
    }

    /// Conservative outward-rounded upper bound on `ln(x)` for `x > 0`.
    #[inline]
    #[must_use]
    pub fn ln_upper(x: f64) -> f64 {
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

    /// Outward-rounded `ln(self)` for `self.lo > 0.0`.
    #[inline]
    #[must_use]
    pub fn ln(self) -> Option<Self> {
        if self.lo <= 0.0 {
            return None;
        }
        Some(Self {
            lo: Self::ln_lower(self.lo),
            hi: Self::ln_upper(self.hi),
        })
    }

    /// Conservative outward-rounded lower bound on `erf(x)`.
    #[inline]
    #[must_use]
    pub fn erf_lower(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        if x == f64::NEG_INFINITY {
            return -1.0;
        }
        step_down_ulps(erf_f64(x), ERF_ULP_MARGIN).max(-1.0)
    }

    /// Conservative outward-rounded upper bound on `erf(x)`.
    #[inline]
    #[must_use]
    pub fn erf_upper(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        if x == f64::NEG_INFINITY {
            return -1.0;
        }
        step_up_ulps(erf_f64(x), ERF_ULP_MARGIN).min(1.0)
    }

    /// Outward-rounded `erf(self)`.
    #[inline]
    #[must_use]
    pub fn erf(self) -> Self {
        Self {
            lo: Self::erf_lower(self.lo),
            hi: Self::erf_upper(self.hi),
        }
    }
}

// ============================================================================
// High-precision pure-Rust erf / erfc / norm_cdf / inv_norm_cdf
// (Cody's rational Chebyshev approximation, ~1e-15 relative accuracy)
// ============================================================================

/// High-accuracy pure-Rust `erf(x)` using Cody's rational Chebyshev approximation.
#[must_use]
#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
pub fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax <= 0.46875 {
        const A: [f64; 5] = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-01,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ];
        let ysq = x * x;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        x * (xnum + A[3]) / (xden + B[3])
    } else {
        let erfc_ax = erfc_positive_large(ax);
        let res = 1.0 - erfc_ax;
        if x < 0.0 { -res } else { res }
    }
}

/// High-accuracy pure-Rust `erfc(x)` using Cody's rational Chebyshev approximation.
#[must_use]
pub fn erfc_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if (-0.46875..=0.46875).contains(&x) {
        1.0 - erf_f64(x)
    } else if x > 0.46875 {
        erfc_positive_large(x)
    } else {
        2.0 - erfc_positive_large(-x)
    }
}

#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
fn erfc_positive_large(ax: f64) -> f64 {
    if ax <= 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-01,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-08,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut xnum = C[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + C[i]) * ax;
            xden = (xden + D[i]) * ax;
        }
        let res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (ax * 16.0).trunc() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * res
    } else if ax < 27.0 {
        const P: [f64; 6] = [
            3.05326634961232344e-01,
            3.60344899949804439e-01,
            1.25781726111229246e-01,
            1.60837851487422766e-02,
            6.58749161529837803e-04,
            1.63153871373020978e-02,
        ];
        const Q: [f64; 5] = [
            2.56852019228982231e00,
            1.87295284992346047e00,
            5.27905102951428412e-01,
            6.05183413124413191e-02,
            2.33520497626869185e-03,
        ];
        let ysq = 1.0 / (ax * ax);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let res = ysq * (xnum + P[4]) / (xden + Q[4]);
        let corr = (INV_SQRT_2PI * core::f64::consts::SQRT_2 - res) / ax;
        let ysq2 = (ax * 16.0).trunc() / 16.0;
        let del = (ax - ysq2) * (ax + ysq2);
        (-ysq2 * ysq2).exp() * (-del).exp() * corr
    } else {
        0.0
    }
}

/// Standard normal CDF `Phi(x)`.
#[inline]
#[must_use]
pub fn norm_cdf_f64(x: f64) -> f64 {
    if x < 0.0 {
        0.5 * erfc_f64(-x * FRAC_1_SQRT_2)
    } else {
        f64::midpoint(1.0, erf_f64(x * FRAC_1_SQRT_2))
    }
}

/// Outward-rounded enclosure of `Phi(hi) - Phi(lo)` for `lo <= hi`.
///
/// Avoids catastrophic cancellation in both tails by using `erfc` when `lo > 0` or `hi < 0`.
#[must_use]
pub fn norm_cdf_diff_interval(lo: f64, hi: f64) -> Interval {
    if hi <= lo {
        return Interval::point(0.0);
    }
    if lo >= 0.0 {
        // Phi(hi) - Phi(lo) = 0.5 * (erfc(lo / sqrt(2)) - erfc(hi / sqrt(2)))
        let a = lo * FRAC_1_SQRT_2;
        let b = hi * FRAC_1_SQRT_2;
        let lower_tail_lo = step_down_ulps(erfc_f64(a), ERF_ULP_MARGIN).max(0.0);
        let lower_tail_hi = step_up_ulps(erfc_f64(a), ERF_ULP_MARGIN).min(2.0);
        let upper_tail_lo = step_down_ulps(erfc_f64(b), ERF_ULP_MARGIN).max(0.0);
        let upper_tail_hi = step_up_ulps(erfc_f64(b), ERF_ULP_MARGIN).min(2.0);
        let diff_lo = (0.5 * (lower_tail_lo - upper_tail_hi)).next_down().max(0.0);
        let diff_hi = (0.5 * (lower_tail_hi - upper_tail_lo)).next_up().min(1.0);
        Interval {
            lo: diff_lo,
            hi: diff_hi.max(diff_lo),
        }
    } else if hi <= 0.0 {
        // Symmetry: Phi(hi) - Phi(lo) = Phi(-lo) - Phi(-hi)
        norm_cdf_diff_interval(-hi, -lo)
    } else {
        // lo < 0 < hi: 0.5 * (erf(hi / sqrt(2)) - erf(lo / sqrt(2)))
        let a = Interval::point(lo).mul(Interval::point(FRAC_1_SQRT_2));
        let b = Interval::point(hi).mul(Interval::point(FRAC_1_SQRT_2));
        let erf_a = a.erf();
        let erf_b = b.erf();
        let diff = erf_b.sub(erf_a).mul(Interval::point(0.5));
        Interval {
            lo: diff.lo.max(0.0),
            hi: diff.hi.min(1.0).max(diff.lo.max(0.0)),
        }
    }
}

/// Inverse standard normal CDF `Phi^{-1}(p)` for `p in (0, 1)`.
///
/// Uses Acklam's rational approximation followed by two Halley refinement steps.
#[must_use]
#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
pub fn inv_norm_cdf_f64(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;

    let mut x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps for full 53-bit f64 precision.
    for _ in 0..2 {
        let err = norm_cdf_f64(x) - p;
        let pdf = INV_SQRT_2PI * (-0.5 * x * x).exp();
        if pdf > 0.0 {
            let u = err / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    x
}

// ============================================================================
// Exact 1D Tilted-Uniform & Tilted-Gaussian Integrals + Sampling
// ============================================================================

/// Outward-rounded enclosure of `ln(int_{lo}^{hi} exp(a * x) dx)`.
#[must_use]
pub fn log_tilted_1d_integral(lo: f64, hi: f64, a: f64) -> Interval {
    let w_iv = Interval::point(hi).sub(Interval::point(lo));
    if w_iv.hi <= 0.0 {
        return Interval::point(f64::NEG_INFINITY);
    }
    let aw = a * w_iv.midpoint();
    if aw.abs() < 1e-6 {
        let mid = f64::midpoint(lo, hi);
        let half = 0.5 * a * (hi - lo);
        let series = 1.0 + (half * half) / 6.0 + (half * half * half * half) / 120.0;
        let val = a * mid + (hi - lo).ln() + series.ln();
        let slack = 1e-13 * (1.0 + val.abs());
        Interval {
            lo: (val - slack).next_down(),
            hi: (val + slack).next_up(),
        }
    } else if a > 0.0 {
        let val = a * hi + (-(-a * (hi - lo)).exp_m1()).ln() - a.ln();
        let slack = 1e-13 * (1.0 + val.abs());
        Interval {
            lo: (val - slack).next_down(),
            hi: (val + slack).next_up(),
        }
    } else {
        let val = a * lo + (-(a * (hi - lo)).exp_m1()).ln() - (-a).ln();
        let slack = 1e-13 * (1.0 + val.abs());
        Interval {
            lo: (val - slack).next_down(),
            hi: (val + slack).next_up(),
        }
    }
}

/// Sample `X ~ density proportional to exp(a * x)` on `[lo, hi]` using inverse CDF.
#[must_use]
pub fn sample_tilted_1d(lo: f64, hi: f64, a: f64, u: f64) -> f64 {
    let w = hi - lo;
    let aw = a * w;
    if aw.abs() < 1e-7 {
        let frac = (u + 0.5 * aw * u * (1.0 - u)).clamp(0.0, 1.0);
        return (lo + frac * w).clamp(lo, hi);
    }
    let x = if a > 0.0 {
        let inner = (1.0 - u).mul_add((-aw).exp(), u);
        hi + inner.ln() / a
    } else {
        let inner = 1.0 + u * aw.exp_m1();
        lo + inner.ln() / a
    };
    x.clamp(lo, hi)
}

/// Sample `Z ~ N(0, 1)` truncated to `[a, b]` with `a > 0` using Robert (1995)'s exact
/// exponential-proposal accept-reject algorithm (`alpha* = (a + sqrt(a^2 + 4)) / 2`).
///
/// Proposes from `Exp(alpha*)` truncated to `[a, b]` and accepts with probability
/// `exp(-0.5 * ((z - alpha*)^2 - (min(alpha*, b) - alpha*)^2))`, producing draws from
/// the exact truncated standard normal law with high acceptance across all tails
/// (`[6, 12]`, `[20, 30]`, narrow or wide).
fn sample_robert_right_tail(a: f64, b: f64, rng: &mut Substream) -> f64 {
    if !a.is_finite() || b <= a {
        return a;
    }
    // Overflow-safe optimal rate alpha* = (a + sqrt(a^2 + 4)) / 2:
    // for a >= 1e8, sqrt(a^2 + 4) = a + 2/a to full f64 precision and never overflows a*a.
    let alpha = if a >= 1e8 {
        a + 1.0 / a
    } else {
        f64::midpoint(a, a.hypot(2.0))
    };
    if !alpha.is_finite() || alpha <= 0.0 {
        return a;
    }
    let m = alpha.min(b);
    let m_diff = m - alpha;
    let m_shift = m_diff * m_diff;
    loop {
        let u1 = rng.uniform_f64();
        let z = if b.is_finite() {
            sample_tilted_1d(a, b, -alpha, u1)
        } else {
            a - u1.ln() / alpha
        };
        let u2 = rng.uniform_f64();
        let diff = z - alpha;
        let log_acc = if diff.is_finite() && diff.abs() <= 1e150 {
            -0.5 * (diff * diff - m_shift)
        } else {
            f64::NEG_INFINITY
        };
        if u2.ln() <= log_acc {
            return z.clamp(a, b);
        }
    }
}

/// Compute `(bound - mu) / sigma` without intermediate overflow when `bound` and `mu`
/// have large opposite signs (e.g. `mu = -1e308, sigma = 1e308, bound = 1e308 => 2.0`).
#[inline]
fn standardize_bound(bound: f64, mu: f64, sigma: f64) -> f64 {
    let diff = bound - mu;
    if diff.is_finite() {
        diff / sigma
    } else {
        bound / sigma - mu / sigma
    }
}

/// Reconstruct `mu + sigma * z` clamped to `[lo, hi]` using fused multiply-add so large
/// canceling terms (e.g. `mu = -1e308, sigma = 1e308, z = 2.25`) do not overflow `sigma * z`.
#[inline]
fn reconstruct_from_z(mu: f64, sigma: f64, z: f64, lo: f64, hi: f64) -> f64 {
    let x = sigma.mul_add(z, mu);
    if x.is_finite() {
        x.clamp(lo, hi)
    } else {
        let half = (0.5 * sigma).mul_add(z, 0.5 * mu);
        (2.0 * half).clamp(lo, hi)
    }
}

/// Exact tail-stable sampler for `X ~ N(mu, sigma^2)` truncated to `[lo, hi]` using `rng`.
///
/// Uses inverse-CDF in the central region where `Phi(z_hi) - Phi(z_lo)` is well-conditioned,
/// and Robert (1995)'s exact exponential-proposal accept-reject algorithm in the tails
/// (`z_lo >= 5.0` or `z_hi <= -5.0`, or ultra-narrow intervals) so the sampled law matches
/// the exact truncated-Gaussian density across all tails (`[6, 12]`, `[20, 30]`, etc.).
pub fn sample_truncated_normal_1d_rng(
    mu: f64,
    sigma: f64,
    lo: f64,
    hi: f64,
    rng: &mut Substream,
) -> f64 {
    if sigma <= 0.0 || !sigma.is_finite() || hi <= lo {
        return lo.clamp(lo, hi);
    }
    let z_lo = standardize_bound(lo, mu, sigma);
    let z_hi = standardize_bound(hi, mu, sigma);
    if z_lo.is_nan() || z_hi.is_nan() {
        return lo.clamp(lo, hi);
    }
    if z_lo.is_infinite() {
        return if z_lo.is_sign_positive() {
            lo
        } else if z_hi.is_infinite() && z_hi.is_sign_positive() {
            reconstruct_from_z(mu, sigma, rng.normal_f64(), lo, hi)
        } else if z_hi <= -5.0 {
            let z_draw = -sample_robert_right_tail(-z_hi, f64::INFINITY, rng);
            reconstruct_from_z(mu, sigma, z_draw, lo, hi)
        } else {
            let cdf_b = norm_cdf_f64(z_hi);
            let prob = rng.uniform_f64() * cdf_b;
            let z_draw = inv_norm_cdf_f64(prob.clamp(1e-15, 1.0 - 1e-15));
            reconstruct_from_z(mu, sigma, z_draw, lo, hi)
        };
    }
    if z_hi.is_infinite() {
        return if z_hi.is_sign_negative() {
            hi
        } else if z_lo >= 5.0 {
            let z_draw = sample_robert_right_tail(z_lo, f64::INFINITY, rng);
            reconstruct_from_z(mu, sigma, z_draw, lo, hi)
        } else {
            let cdf_a = norm_cdf_f64(z_lo);
            let prob = cdf_a + rng.uniform_f64() * (1.0 - cdf_a);
            let z_draw = inv_norm_cdf_f64(prob.clamp(1e-15, 1.0 - 1e-15));
            reconstruct_from_z(mu, sigma, z_draw, lo, hi)
        };
    }
    if z_lo >= 5.0 {
        let z_draw = sample_robert_right_tail(z_lo, z_hi, rng);
        return reconstruct_from_z(mu, sigma, z_draw, lo, hi);
    }
    if z_hi <= -5.0 {
        let z_draw = -sample_robert_right_tail(-z_hi, -z_lo, rng);
        return reconstruct_from_z(mu, sigma, z_draw, lo, hi);
    }
    let cdf_a = norm_cdf_f64(z_lo);
    let cdf_b = norm_cdf_f64(z_hi);
    if cdf_b - cdf_a > 1e-12 {
        let u = rng.uniform_f64();
        let prob = cdf_a + u * (cdf_b - cdf_a);
        let z_draw = inv_norm_cdf_f64(prob.clamp(1e-15, 1.0 - 1e-15));
        return reconstruct_from_z(mu, sigma, z_draw, lo, hi);
    }
    if z_lo > 0.0 {
        let z_draw = sample_robert_right_tail(z_lo, z_hi, rng);
        return reconstruct_from_z(mu, sigma, z_draw, lo, hi);
    }
    if z_hi < 0.0 {
        let z_draw = -sample_robert_right_tail(-z_hi, -z_lo, rng);
        return reconstruct_from_z(mu, sigma, z_draw, lo, hi);
    }
    // Ultra-narrow interval straddling 0: uniform accept-reject with exp(-0.5 * z^2)
    let z_draw = loop {
        let z = z_lo + rng.uniform_f64() * (z_hi - z_lo);
        if rng.uniform_f64().ln() <= -0.5 * z * z {
            break z;
        }
    };
    reconstruct_from_z(mu, sigma, z_draw, lo, hi)
}

/// Sample `X ~ N(mu, sigma^2)` truncated to `[lo, hi]` given `u in (0, 1)`.
///
/// Uses inverse-CDF in the central region and delegates tail regions (`z_lo >= 5.0` or
/// `z_hi <= -5.0`) to Robert (1995)'s exact accept-reject sampler via a deterministic
/// `Philox-4x32` substream derived from `u`.
#[must_use]
pub fn sample_truncated_normal_1d(mu: f64, sigma: f64, lo: f64, hi: f64, u: f64) -> f64 {
    if sigma <= 0.0 || !sigma.is_finite() || hi <= lo {
        return lo.clamp(lo, hi);
    }
    let z_lo = standardize_bound(lo, mu, sigma);
    let z_hi = standardize_bound(hi, mu, sigma);
    if !z_lo.is_finite() || !z_hi.is_finite() || z_lo >= 5.0 || z_hi <= -5.0 {
        let mut rng = Substream::new(
            u.to_bits(),
            numenomics_core::rng::PhaseDomain::Production,
            0x524F_4254,
            0,
        );
        return sample_truncated_normal_1d_rng(mu, sigma, lo, hi, &mut rng);
    }
    let cdf_a = norm_cdf_f64(z_lo);
    let cdf_b = norm_cdf_f64(z_hi);
    if cdf_b - cdf_a <= 1e-12 {
        let mut rng = Substream::new(
            u.to_bits(),
            numenomics_core::rng::PhaseDomain::Production,
            0x524F_4254,
            1,
        );
        return sample_truncated_normal_1d_rng(mu, sigma, lo, hi, &mut rng);
    }
    let prob = cdf_a + u * (cdf_b - cdf_a);
    let z_draw = inv_norm_cdf_f64(prob.clamp(1e-15, 1.0 - 1e-15));
    reconstruct_from_z(mu, sigma, z_draw, lo, hi)
}

/// Outward-rounded enclosure of `ln(int_{lo}^{hi} exp(a * x) dx)` for interval slope `a in a_iv`.
#[must_use]
pub fn log_tilted_1d_integral_interval(lo: f64, hi: f64, a_iv: Interval) -> Interval {
    let a_mid = a_iv.midpoint();
    let da = a_iv.sub(Interval::point(a_mid));
    let x_iv = Interval::point(lo).hull(Interval::point(hi));
    log_tilted_1d_integral(lo, hi, a_mid).add(da.mul(x_iv))
}

/// Outward-rounded enclosure of
/// `ln(int_{lo}^{hi} (1 / sqrt(2*pi)) * exp(-0.5 * z^2 + alpha * z + 0.5 * beta * z^2) dz)`
/// with interval-carried `alpha_iv` and `beta_iv` (`F-7`).
///
/// Requires `tau = 1.0 - beta >= 0.0` (concave or linear combined exponent).
#[must_use]
pub fn log_tilted_gaussian_1d_integral_interval(
    lo: f64,
    hi: f64,
    alpha_iv: Interval,
    beta_iv: Interval,
) -> Interval {
    let tau_iv = Interval::point(1.0).sub(beta_iv);
    if tau_iv.lo <= 1e-14 {
        // Linear/flat exponent: int exp(alpha * z - 0.5 * tau * z^2) dz / sqrt(2*pi)
        let z_iv = Interval::point(lo).hull(Interval::point(hi));
        let rem = Interval::point(-0.5).mul(tau_iv).mul(z_iv.sq());
        let tilted = log_tilted_1d_integral_interval(lo, hi, alpha_iv);
        return tilted.sub(HALF_LN_2PI_IV).add(rem);
    }
    let sqrt_tau = tau_iv
        .sqrt()
        .unwrap_or_else(|| Interval::point(tau_iv.lo.max(0.0).sqrt()));
    // Peak term: alpha^2 / (2 * tau)
    let peak = alpha_iv
        .sq()
        .div(tau_iv.mul(Interval::point(2.0)))
        .unwrap_or(Interval::point(0.0));
    let mu_iv = alpha_iv
        .div(tau_iv)
        .unwrap_or_else(|| Interval::point(alpha_iv.midpoint() / tau_iv.midpoint()));
    let a_iv = sqrt_tau.mul(Interval::point(lo).sub(mu_iv));
    let b_iv = sqrt_tau.mul(Interval::point(hi).sub(mu_iv));
    // Monotonicity of Phi(b) - Phi(a): decreasing in a, increasing in b.
    let mass_lo = if a_iv.hi < b_iv.lo {
        norm_cdf_diff_interval(a_iv.hi, b_iv.lo).lo.max(0.0)
    } else {
        0.0
    };
    let mass_hi = norm_cdf_diff_interval(a_iv.lo, b_iv.hi).hi;
    let log_mass = if mass_lo > 0.0 {
        Interval {
            lo: Interval::ln_lower(mass_lo),
            hi: Interval::ln_upper(mass_hi),
        }
    } else {
        // Fallback when cell mass underflows in standard coordinates:
        // bound integrand via tilted linear approximation around midpoint
        let mid = f64::midpoint(lo, hi);
        let mid_iv = Interval::point(mid);
        let slope_iv = alpha_iv.sub(tau_iv.mul(mid_iv));
        let z_iv = Interval::point(lo).hull(Interval::point(hi));
        let dev = z_iv.sub(mid_iv);
        let quad_rem = Interval::point(-0.5).mul(tau_iv).mul(dev.sq());
        let base_val_iv = Interval::point(-0.5)
            .mul(tau_iv)
            .mul(mid_iv.sq())
            .add(alpha_iv.mul(mid_iv));
        let tilted = log_tilted_1d_integral_interval(lo - mid, hi - mid, slope_iv);
        return base_val_iv.sub(HALF_LN_2PI_IV).add(tilted).add(quad_rem);
    };
    let log_sqrt_tau = sqrt_tau.ln().unwrap_or(Interval::point(0.0));
    peak.add(log_mass).sub(log_sqrt_tau)
}

/// Outward-rounded enclosure of
/// `ln(int_{lo}^{hi} (1 / sqrt(2*pi)) * exp(-0.5 * z^2 + alpha * z + 0.5 * beta * z^2) dz)`.
///
/// Requires `tau = 1.0 - beta >= 0.0` (concave or linear combined exponent).
#[must_use]
pub fn log_tilted_gaussian_1d_integral(lo: f64, hi: f64, alpha: f64, beta: f64) -> Interval {
    log_tilted_gaussian_1d_integral_interval(lo, hi, Interval::point(alpha), Interval::point(beta))
}

// ============================================================================
// ResidualEnclosureTarget & 2nd-Order Taylor Arithmetic
// ============================================================================

/// Reference measure for `CertifiedCore` cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReferenceMeasureKind {
    /// Standard normal reference `phi(z) = (2*pi)^{-d/2} exp(-0.5 ||z||^2)`.
    StandardNormal,
    /// Lebesgue measure `dz` on the box.
    Lebesgue,
}

/// Sound enclosure of the log-residual `r(z)` on an axis-aligned box cell `[cell_lo, cell_hi]`.
///
/// Under [`ReferenceMeasureKind::StandardNormal`], the target unnormalized density is
/// `p(z) = phi(z) * exp(r(z))`. Under [`ReferenceMeasureKind::Lebesgue`], `p(z) = exp(r(z))`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ResidualEnclosure {
    /// Constant residual bounds `r(z) in [lo, hi]` on the cell.
    Constant(Interval),
    /// 2nd-order quadratic Taylor enclosure on the cell:
    /// `r(z) in const_term + sum_j (linear[j] * (z_j - center[j]) + 0.5 * quad_diag[j] * (z_j - center[j])^2) + remainder`.
    QuadraticTaylor {
        /// Expansion center (typically cell midpoint).
        center: Vec<f64>,
        /// Value `r(center)` (or interval center).
        const_term: f64,
        /// Linear coefficients `linear[j] = d/dz_j r(center)`.
        linear: Vec<f64>,
        /// Diagonal quadratic coefficients `quad_diag[j] = d^2/dz_j^2 r(center)`.
        quad_diag: Vec<f64>,
        /// Sound outward-rounded remainder interval covering higher-order & off-diagonal terms.
        remainder: Interval,
    },
}

/// Verifier-trusted target representation for `CertifiedCore`.
pub trait ResidualEnclosureTarget: core::fmt::Debug + Send + Sync {
    /// Canonical 32-byte digest identifying this target.
    fn target_digest(&self) -> [u8; 32];

    /// Ambient dimension `d_c` of the core.
    fn dim(&self) -> usize;

    /// Reference measure (`StandardNormal` or `Lebesgue`).
    fn reference_measure(&self) -> ReferenceMeasureKind;

    /// Exact point evaluation of the log-residual `r(z)` (excluding `log phi(z)` if
    /// `StandardNormal`, or full `log p(z)` if `Lebesgue`).
    fn eval_log_residual(&self, z: &[f64]) -> Option<f64>;

    /// Sound enclosure of `r(z)` on `[cell_lo, cell_hi]`.
    fn residual_enclosure(&self, cell_lo: &[f64], cell_hi: &[f64]) -> Option<ResidualEnclosure>;

    /// Verifier-trusted upper bound on exterior integral mass `int_{R^d \ B} p(z) dz`.
    ///
    /// Returns `None` if the exterior tail is unbounded or unverified (causing `CertifiedCore`
    /// to refuse full-space claims and label box-conditional scope explicitly).
    fn exterior_tail_upper_bound(&self, domain_lo: &[f64], domain_hi: &[f64]) -> Option<f64>;
}

/// Exact/outward-rounded cell mass bounds `[mass_lo, mass_hi]` and log-proposal mass
/// for a cell `[cell_lo, cell_hi]` under `measure` and `enclosure`.
///
/// Both `mass_lo` and `mass_hi` use the **same** exact closed-form 1D `erf` / tilted
/// cell integral, differing only by `exp(remainder.lo)` vs `exp(remainder.hi)`!
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn compute_cell_mass_bounds(
    measure: ReferenceMeasureKind,
    cell_lo: &[f64],
    cell_hi: &[f64],
    enclosure: &ResidualEnclosure,
) -> Option<(f64, f64, f64)> {
    let d = cell_lo.len();
    if d == 0 || cell_hi.len() != d {
        return None;
    }

    match enclosure {
        ResidualEnclosure::Constant(rem) => {
            if !rem.is_valid_finite() {
                return None;
            }
            let mut log_q = Interval::point(0.0);
            for j in 0..d {
                if cell_lo[j] >= cell_hi[j] {
                    return None;
                }
                let q_j = match measure {
                    ReferenceMeasureKind::StandardNormal => {
                        norm_cdf_diff_interval(cell_lo[j], cell_hi[j])
                    }
                    ReferenceMeasureKind::Lebesgue => {
                        Interval::point(cell_hi[j]).sub(Interval::point(cell_lo[j]))
                    }
                };
                let lq = q_j.ln()?;
                log_q = log_q.add(lq);
            }
            let log_lo = log_q.lo + rem.lo;
            let log_hi = log_q.hi + rem.hi;
            let mass_lo = Interval::exp_lower(log_lo);
            let mass_hi = Interval::exp_upper(log_hi);
            let log_prop = log_q.midpoint() + rem.hi;
            if mass_lo.is_finite() && mass_hi.is_finite() && log_prop.is_finite() {
                Some((mass_lo, mass_hi.max(mass_lo), log_prop))
            } else {
                None
            }
        }
        ResidualEnclosure::QuadraticTaylor {
            center,
            const_term,
            linear,
            quad_diag,
            remainder,
        } => {
            if center.len() != d
                || linear.len() != d
                || quad_diag.len() != d
                || !const_term.is_finite()
                || !remainder.is_valid_finite()
            {
                return None;
            }
            // Rewrite c0 + sum_j (l_j (z_j - c_j) + 0.5 q_j (z_j - c_j)^2)
            // into c_abs + sum_j (alpha_j z_j + 0.5 beta_j z_j^2)
            let mut log_base_iv = Interval::point(*const_term);
            let mut log_int_iv = Interval::point(0.0);
            let mut convex_extra = Interval::point(0.0);

            for j in 0..d {
                let lo = cell_lo[j];
                let hi = cell_hi[j];
                if lo >= hi {
                    return None;
                }
                let cj = center[j];
                let lj = linear[j];
                let qj = quad_diag[j];
                if !cj.is_finite() || !lj.is_finite() || !qj.is_finite() {
                    return None;
                }

                // Shift to z_j = 0:
                // l_j (z_j - c_j) + 0.5 q_j (z_j - c_j)^2
                //   = (-l_j c_j + 0.5 q_j c_j^2) + (l_j - q_j c_j) z_j + 0.5 q_j z_j^2
                let c_iv = Interval::point(cj);
                let l_iv = Interval::point(lj);
                let q_iv = Interval::point(qj);
                let shift_const = l_iv
                    .mul(c_iv)
                    .neg()
                    .add(Interval::point(0.5).mul(q_iv).mul(c_iv.sq()));
                log_base_iv = log_base_iv.add(shift_const);

                let alpha_iv = l_iv.sub(q_iv.mul(c_iv));
                let beta_iv = q_iv;
                let beta = qj;

                match measure {
                    ReferenceMeasureKind::StandardNormal => {
                        let tau_iv = Interval::point(1.0).sub(beta_iv);
                        if tau_iv.lo >= -1e-14 {
                            let int_j =
                                log_tilted_gaussian_1d_integral_interval(lo, hi, alpha_iv, beta_iv);
                            log_int_iv = log_int_iv.add(int_j);
                        } else {
                            // Convex combined exponent (tau < 0): bound 0.5 * (-tau) * z^2 linearly
                            // via secant upper bound and midpoint tangent lower bound on [lo, hi].
                            let pos_quad_iv = Interval::point(-0.5).mul(tau_iv);
                            let mid = f64::midpoint(lo, hi);
                            let mid_iv = Interval::point(mid);
                            let dev = Interval::point(lo).hull(Interval::point(hi)).sub(mid_iv);
                            let err = Interval {
                                lo: 0.0,
                                hi: pos_quad_iv.mul(dev.sq()).hi.max(0.0),
                            };
                            convex_extra = convex_extra.add(err);
                            let lin_slope_iv =
                                alpha_iv.add(Interval::point(2.0).mul(pos_quad_iv).mul(mid_iv));
                            let base_shift_iv = pos_quad_iv.neg().mul(mid_iv.sq());
                            log_base_iv = log_base_iv.add(base_shift_iv);
                            let int_j = log_tilted_1d_integral_interval(lo, hi, lin_slope_iv)
                                .sub(HALF_LN_2PI_IV);
                            log_int_iv = log_int_iv.add(int_j);
                        }
                    }
                    ReferenceMeasureKind::Lebesgue => {
                        if beta == 0.0 {
                            let int_j = log_tilted_1d_integral_interval(lo, hi, alpha_iv);
                            log_int_iv = log_int_iv.add(int_j);
                        } else if beta.abs() <= 1e-14 {
                            // Never drop a nonzero quadratic term without enclosing
                            // 0.5 * beta * (z - mid)^2 over the full cell width!
                            let mid = f64::midpoint(lo, hi);
                            let mid_iv = Interval::point(mid);
                            let half_beta_iv = Interval::point(0.5).mul(beta_iv);
                            let dev = Interval::point(lo).hull(Interval::point(hi)).sub(mid_iv);
                            let quad_rem = half_beta_iv.mul(dev.sq());
                            convex_extra = convex_extra.add(quad_rem);
                            let lin_slope_iv = alpha_iv.add(beta_iv.mul(mid_iv));
                            let base_shift_iv = half_beta_iv.neg().mul(mid_iv.sq());
                            log_base_iv = log_base_iv.add(base_shift_iv);
                            let int_j = log_tilted_1d_integral_interval(lo, hi, lin_slope_iv);
                            log_int_iv = log_int_iv.add(int_j);
                        } else if beta < 0.0 {
                            // Concave Gaussian under Lebesgue: complete the square with full intervals
                            let std_tau_iv = beta_iv.neg();
                            let mu_iv = alpha_iv.div(std_tau_iv)?;
                            let sqrt_tau_iv = std_tau_iv.sqrt()?;
                            let peak_iv =
                                alpha_iv.sq().div(std_tau_iv.mul(Interval::point(2.0)))?;
                            let a_iv = sqrt_tau_iv.mul(Interval::point(lo).sub(mu_iv));
                            let b_iv = sqrt_tau_iv.mul(Interval::point(hi).sub(mu_iv));
                            let mass_lo = if a_iv.hi < b_iv.lo {
                                norm_cdf_diff_interval(a_iv.hi, b_iv.lo).lo.max(0.0)
                            } else {
                                0.0
                            };
                            let mass_hi = norm_cdf_diff_interval(a_iv.lo, b_iv.hi).hi;
                            let log_m = Interval {
                                lo: mass_lo,
                                hi: mass_hi,
                            }
                            .ln()?;
                            let half_ln_2pi_over_tau_iv =
                                HALF_LN_2PI_IV.sub(Interval::point(0.5).mul(std_tau_iv.ln()?));
                            log_int_iv = log_int_iv
                                .add(peak_iv)
                                .add(half_ln_2pi_over_tau_iv)
                                .add(log_m);
                        } else {
                            // Convex quadratic under Lebesgue: tangent linear + quadratic remainder
                            let mid = f64::midpoint(lo, hi);
                            let mid_iv = Interval::point(mid);
                            let pos_quad_iv = Interval::point(0.5).mul(beta_iv);
                            let dev = Interval::point(lo).hull(Interval::point(hi)).sub(mid_iv);
                            let err = Interval {
                                lo: 0.0,
                                hi: pos_quad_iv.mul(dev.sq()).hi.max(0.0),
                            };
                            convex_extra = convex_extra.add(err);
                            let lin_slope_iv =
                                alpha_iv.add(Interval::point(2.0).mul(pos_quad_iv).mul(mid_iv));
                            let base_shift_iv = pos_quad_iv.neg().mul(mid_iv.sq());
                            log_base_iv = log_base_iv.add(base_shift_iv);
                            let int_j = log_tilted_1d_integral_interval(lo, hi, lin_slope_iv);
                            log_int_iv = log_int_iv.add(int_j);
                        }
                    }
                }
            }

            let total_log = log_base_iv
                .add(log_int_iv)
                .add(*remainder)
                .add(convex_extra);
            let mass_lo = Interval::exp_lower(total_log.lo);
            let mass_hi = Interval::exp_upper(total_log.hi);
            let log_prop =
                (log_base_iv.midpoint() + log_int_iv.midpoint() + remainder.hi + convex_extra.hi)
                    .next_up();
            if mass_lo.is_finite() && mass_hi.is_finite() && log_prop.is_finite() {
                Some((mass_lo, mass_hi.max(mass_lo), log_prop))
            } else {
                None
            }
        }
    }
}

/// Draw one exact sample `z` from the cell's proposal distribution `q_k` given uniform
/// coordinates `u` in `(0, 1)^d`, returning `(z, log_q_norm(z))`.
#[must_use]
pub fn sample_cell_proposal_from_u(
    measure: ReferenceMeasureKind,
    cell_lo: &[f64],
    cell_hi: &[f64],
    enclosure: &ResidualEnclosure,
    log_cell_prop_mass: f64,
    u_coords: &[f64],
) -> (Vec<f64>, f64) {
    let d = cell_lo.len();
    let mut z = vec![0.0; d];
    let mut log_unnorm;

    match enclosure {
        ResidualEnclosure::Constant(rem) => {
            log_unnorm = rem.hi;
            for j in 0..d {
                let u = u_coords[j];
                let zj = match measure {
                    ReferenceMeasureKind::StandardNormal => {
                        let v = sample_truncated_normal_1d(0.0, 1.0, cell_lo[j], cell_hi[j], u);
                        log_unnorm += -0.5 * v * v - HALF_LN_2PI;
                        v
                    }
                    ReferenceMeasureKind::Lebesgue => cell_lo[j] + u * (cell_hi[j] - cell_lo[j]),
                };
                z[j] = zj;
            }
        }
        ResidualEnclosure::QuadraticTaylor {
            center,
            const_term,
            linear,
            quad_diag,
            remainder,
        } => {
            log_unnorm = *const_term + remainder.hi;
            for j in 0..d {
                let u = u_coords[j];
                let lo = cell_lo[j];
                let hi = cell_hi[j];
                let cj = center[j];
                let lj = linear[j];
                let qj = quad_diag[j];
                let alpha = lj - qj * cj;
                let shift_c = -lj * cj + 0.5 * qj * cj * cj;
                log_unnorm += shift_c;

                let zj = match measure {
                    ReferenceMeasureKind::StandardNormal => {
                        let tau = 1.0 - qj;
                        if tau > 1e-14 {
                            let mu = alpha / tau;
                            let sigma = 1.0 / tau.sqrt();
                            let v = sample_truncated_normal_1d(mu, sigma, lo, hi, u);
                            log_unnorm += -0.5 * v * v - HALF_LN_2PI + alpha * v + 0.5 * qj * v * v;
                            v
                        } else if tau >= -1e-14 {
                            let v = sample_tilted_1d(lo, hi, alpha, u);
                            log_unnorm += -HALF_LN_2PI + alpha * v;
                            v
                        } else {
                            let pos_quad = -0.5 * tau;
                            let mid = f64::midpoint(lo, hi);
                            let dev_max = (hi - mid).max(mid - lo);
                            let lin_slope = alpha + 2.0 * pos_quad * mid;
                            let base_shift = -pos_quad * mid * mid + pos_quad * dev_max * dev_max;
                            let v = sample_tilted_1d(lo, hi, lin_slope, u);
                            log_unnorm += -HALF_LN_2PI + base_shift + lin_slope * v;
                            v
                        }
                    }
                    ReferenceMeasureKind::Lebesgue => {
                        if qj == 0.0 {
                            let v = sample_tilted_1d(lo, hi, alpha, u);
                            log_unnorm += alpha * v;
                            v
                        } else if qj.abs() <= 1e-14 {
                            let mid = f64::midpoint(lo, hi);
                            let dev_max = (hi - mid).max(mid - lo);
                            let lin_slope = alpha + qj * mid;
                            let quad_hi = (0.5 * qj * dev_max * dev_max).max(0.0);
                            let base_shift = -0.5 * qj * mid * mid + quad_hi;
                            let v = sample_tilted_1d(lo, hi, lin_slope, u);
                            log_unnorm += base_shift + lin_slope * v;
                            v
                        } else if qj < 0.0 {
                            let tau = -qj;
                            let mu = alpha / tau;
                            let sigma = 1.0 / tau.sqrt();
                            let v = sample_truncated_normal_1d(mu, sigma, lo, hi, u);
                            log_unnorm += alpha * v + 0.5 * qj * v * v;
                            v
                        } else {
                            let pos_quad = 0.5 * qj;
                            let mid = f64::midpoint(lo, hi);
                            let dev_max = (hi - mid).max(mid - lo);
                            let lin_slope = alpha + 2.0 * pos_quad * mid;
                            let base_shift = -pos_quad * mid * mid + pos_quad * dev_max * dev_max;
                            let v = sample_tilted_1d(lo, hi, lin_slope, u);
                            log_unnorm += base_shift + lin_slope * v;
                            v
                        }
                    }
                };
                z[j] = zj;
            }
        }
    }

    (z, log_unnorm - log_cell_prop_mass)
}

/// Draw one exact sample `z` from the cell's proposal distribution `q_k` using `rng`,
/// returning `(z, log_q_norm(z))`.
#[allow(clippy::too_many_lines)]
pub fn sample_cell_proposal(
    measure: ReferenceMeasureKind,
    cell_lo: &[f64],
    cell_hi: &[f64],
    enclosure: &ResidualEnclosure,
    log_cell_prop_mass: f64,
    rng: &mut Substream,
) -> (Vec<f64>, f64) {
    let d = cell_lo.len();
    let mut z = vec![0.0; d];
    let mut log_unnorm;

    match enclosure {
        ResidualEnclosure::Constant(rem) => {
            log_unnorm = rem.hi;
            for j in 0..d {
                let zj = match measure {
                    ReferenceMeasureKind::StandardNormal => {
                        let v =
                            sample_truncated_normal_1d_rng(0.0, 1.0, cell_lo[j], cell_hi[j], rng);
                        log_unnorm += -0.5 * v * v - HALF_LN_2PI;
                        v
                    }
                    ReferenceMeasureKind::Lebesgue => {
                        cell_lo[j] + rng.uniform_f64() * (cell_hi[j] - cell_lo[j])
                    }
                };
                z[j] = zj;
            }
        }
        ResidualEnclosure::QuadraticTaylor {
            center,
            const_term,
            linear,
            quad_diag,
            remainder,
        } => {
            log_unnorm = *const_term + remainder.hi;
            for j in 0..d {
                let lo = cell_lo[j];
                let hi = cell_hi[j];
                let cj = center[j];
                let lj = linear[j];
                let qj = quad_diag[j];
                let alpha = lj - qj * cj;
                let shift_c = -lj * cj + 0.5 * qj * cj * cj;
                log_unnorm += shift_c;

                let zj = match measure {
                    ReferenceMeasureKind::StandardNormal => {
                        let tau = 1.0 - qj;
                        if tau > 1e-14 {
                            let mu = alpha / tau;
                            let sigma = 1.0 / tau.sqrt();
                            let v = sample_truncated_normal_1d_rng(mu, sigma, lo, hi, rng);
                            log_unnorm += -0.5 * v * v - HALF_LN_2PI + alpha * v + 0.5 * qj * v * v;
                            v
                        } else if tau >= -1e-14 {
                            let v = sample_tilted_1d(lo, hi, alpha, rng.uniform_f64());
                            log_unnorm += -HALF_LN_2PI + alpha * v;
                            v
                        } else {
                            let pos_quad = -0.5 * tau;
                            let mid = f64::midpoint(lo, hi);
                            let dev_max = (hi - mid).max(mid - lo);
                            let lin_slope = alpha + 2.0 * pos_quad * mid;
                            let base_shift = -pos_quad * mid * mid + pos_quad * dev_max * dev_max;
                            let v = sample_tilted_1d(lo, hi, lin_slope, rng.uniform_f64());
                            log_unnorm += -HALF_LN_2PI + base_shift + lin_slope * v;
                            v
                        }
                    }
                    ReferenceMeasureKind::Lebesgue => {
                        if qj == 0.0 {
                            let v = sample_tilted_1d(lo, hi, alpha, rng.uniform_f64());
                            log_unnorm += alpha * v;
                            v
                        } else if qj.abs() <= 1e-14 {
                            let mid = f64::midpoint(lo, hi);
                            let dev_max = (hi - mid).max(mid - lo);
                            let lin_slope = alpha + qj * mid;
                            let quad_hi = (0.5 * qj * dev_max * dev_max).max(0.0);
                            let base_shift = -0.5 * qj * mid * mid + quad_hi;
                            let v = sample_tilted_1d(lo, hi, lin_slope, rng.uniform_f64());
                            log_unnorm += base_shift + lin_slope * v;
                            v
                        } else if qj < 0.0 {
                            let tau = -qj;
                            let mu = alpha / tau;
                            let sigma = 1.0 / tau.sqrt();
                            let v = sample_truncated_normal_1d_rng(mu, sigma, lo, hi, rng);
                            log_unnorm += alpha * v + 0.5 * qj * v * v;
                            v
                        } else {
                            let pos_quad = 0.5 * qj;
                            let mid = f64::midpoint(lo, hi);
                            let dev_max = (hi - mid).max(mid - lo);
                            let lin_slope = alpha + 2.0 * pos_quad * mid;
                            let base_shift = -pos_quad * mid * mid + pos_quad * dev_max * dev_max;
                            let v = sample_tilted_1d(lo, hi, lin_slope, rng.uniform_f64());
                            log_unnorm += base_shift + lin_slope * v;
                            v
                        }
                    }
                };
                z[j] = zj;
            }
        }
    }

    (z, log_unnorm - log_cell_prop_mass)
}

/// Draw an antithetic pair `((z, log_q), (z_anti, log_q_anti))` from `q_k` via `(u, 1 - u)`.
///
/// The paired importance weight `Y = 0.5 * (W(z) + W(z_anti))` is strictly unbiased and remains
/// inside `[mass_lo, mass_hi]` a.s., preserving Lean's `theoremB_unbiased`, `theoremB_stratified`,
/// and `theoremB_hoeffding` verbatim while cancelling odd/linear residuals.
pub fn sample_cell_proposal_antithetic(
    measure: ReferenceMeasureKind,
    cell_lo: &[f64],
    cell_hi: &[f64],
    enclosure: &ResidualEnclosure,
    log_cell_prop_mass: f64,
    rng: &mut Substream,
) -> ((Vec<f64>, f64), (Vec<f64>, f64)) {
    let u: Vec<f64> = (0..cell_lo.len()).map(|_| rng.uniform_f64()).collect();
    let u_anti: Vec<f64> = u
        .iter()
        .map(|&ui| (1.0 - ui).clamp(1e-15, 1.0 - 1e-15))
        .collect();
    let p1 =
        sample_cell_proposal_from_u(measure, cell_lo, cell_hi, enclosure, log_cell_prop_mass, &u);
    let p2 = sample_cell_proposal_from_u(
        measure,
        cell_lo,
        cell_hi,
        enclosure,
        log_cell_prop_mass,
        &u_anti,
    );
    (p1, p2)
}

/// Draw one exact sample directly from the cell's un-tilted reference measure (`ConstantIS`):
/// uniform on `[cell_lo, cell_hi]` under Lebesgue, or truncated `N(0, I)` under `StandardNormal`.
pub fn sample_cell_constant_ref(
    measure: ReferenceMeasureKind,
    cell_lo: &[f64],
    cell_hi: &[f64],
    rng: &mut Substream,
) -> (Vec<f64>, f64) {
    let d = cell_lo.len();
    let mut z = vec![0.0; d];
    let mut log_q = 0.0;
    for j in 0..d {
        let lo = cell_lo[j];
        let hi = cell_hi[j];
        match measure {
            ReferenceMeasureKind::StandardNormal => {
                let v = sample_truncated_normal_1d_rng(0.0, 1.0, lo, hi, rng);
                let mass = norm_cdf_diff_interval(lo, hi).midpoint().max(1e-300);
                log_q += -0.5 * v * v - HALF_LN_2PI - mass.ln();
                z[j] = v;
            }
            ReferenceMeasureKind::Lebesgue => {
                let u = rng.uniform_f64();
                let w = (hi - lo).max(1e-300);
                z[j] = lo + u * w;
                log_q -= w.ln();
            }
        }
    }
    (z, log_q)
}

// ============================================================================
// 2nd-Order Forward-Mode Interval Taylor Helper (`Dual2`)
// ============================================================================

/// Second-order forward-mode dual number `(val, deriv1, deriv2)` over `Interval`
/// for computing sound 1D/box Taylor enclosures of smooth functions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalDual2 {
    /// Function value enclosure.
    pub v: Interval,
    /// First derivative enclosure.
    pub d1: Interval,
    /// Second derivative enclosure (`f''`, not `f''/2`).
    pub d2: Interval,
}

impl IntervalDual2 {
    /// Constant `c`.
    #[inline]
    #[must_use]
    pub const fn constant(c: f64) -> Self {
        Self {
            v: Interval::point(c),
            d1: Interval::point(0.0),
            d2: Interval::point(0.0),
        }
    }

    /// Independent variable `x in iv`.
    #[inline]
    #[must_use]
    pub const fn var(iv: Interval) -> Self {
        Self {
            v: iv,
            d1: Interval::point(1.0),
            d2: Interval::point(0.0),
        }
    }

    /// Addition.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v.add(rhs.v),
            d1: self.d1.add(rhs.d1),
            d2: self.d2.add(rhs.d2),
        }
    }

    /// Subtraction.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v.sub(rhs.v),
            d1: self.d1.sub(rhs.d1),
            d2: self.d2.sub(rhs.d2),
        }
    }

    /// Multiplication.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        let two = Interval::point(2.0);
        Self {
            v: self.v.mul(rhs.v),
            d1: self.d1.mul(rhs.v).add(self.v.mul(rhs.d1)),
            d2: self
                .d2
                .mul(rhs.v)
                .add(two.mul(self.d1).mul(rhs.d1))
                .add(self.v.mul(rhs.d2)),
        }
    }

    /// Division `self / rhs`.
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn div(self, rhs: Self) -> Option<Self> {
        let v = self.v.div(rhs.v)?;
        // (u / w)' = (u' - v * w') / w
        let d1 = self.d1.sub(v.mul(rhs.d1)).div(rhs.v)?;
        // (u / w)'' = (u'' - 2 * d1 * w' - v * w'') / w
        let two = Interval::point(2.0);
        let d2 = self
            .d2
            .sub(two.mul(d1).mul(rhs.d1))
            .sub(v.mul(rhs.d2))
            .div(rhs.v)?;
        Some(Self { v, d1, d2 })
    }

    /// Square `self^2`.
    #[inline]
    #[must_use]
    pub fn sq(self) -> Self {
        let two = Interval::point(2.0);
        Self {
            v: self.v.sq(),
            d1: two.mul(self.v).mul(self.d1),
            d2: two.mul(self.d1.sq().add(self.v.mul(self.d2))),
        }
    }

    /// Exponential `exp(self)`.
    #[inline]
    #[must_use]
    pub fn exp(self) -> Self {
        let ev = self.v.exp();
        let d1 = ev.mul(self.d1);
        let d2 = ev.mul(self.d1.sq().add(self.d2));
        Self { v: ev, d1, d2 }
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    #[must_use]
    pub fn ln(self) -> Option<Self> {
        let lv = self.v.ln()?;
        let inv = Interval::point(1.0).div(self.v)?;
        let d1 = self.d1.mul(inv);
        let d2 = self.d2.mul(inv).sub(d1.sq());
        Some(Self { v: lv, d1, d2 })
    }
}
