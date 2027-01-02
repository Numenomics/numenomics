//! Outward-rounded interval arithmetic and first/second-order Taylor models.
//!
//! * [`Interval`] — sound closed interval `[lo, hi]` (endpoints may be infinite, never `NaN`).
//!   Every arithmetic result is rounded outward with [`f64::next_down`] / [`f64::next_up`];
//!   transcendental functions (whose platform implementations carry no formal ULP
//!   guarantee) are additionally widened by explicit ULP safety slack.
//! * [`TaylorJet2`] — value, gradient, and Hessian diagonal of a log-density at a point.
//! * [`RayTaylor1`] — first-order Taylor model with a rigorous remainder interval along a 1D
//!   ray segment `x + s v`, `s in [0, h]`, for rigorous directional enclosure bounds.

use core::f64::consts::{FRAC_PI_2, PI, TAU};
use core::ops::{Add, Div, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::graph::OpaqueDensity;
use crate::scalar::{BivariateDerivs, Jet2, Real};
use crate::wiener;
use numenomics_core::special;

/// ULP slack applied outward to platform `exp`, `ln`, `ln_1p`, `exp_m1`, `sin`, `cos`.
pub const TRANSCENDENTAL_ULPS: u32 = 8;
/// ULP slack applied outward to the crate's own series-based special functions
/// (`erf`, `lgamma`, `polygamma`, `softplus`, `sigmoid`).
pub const SPECIAL_ULPS: u32 = 64;
/// Additional absolute slack for special functions near their zeros (`lgamma(1) = 0`, ...).
pub const SPECIAL_ABS_SLACK: f64 = 1e-14;

/// IEEE-754 `f64` sign-bit mask.
const SIGN_BIT: u64 = 1u64 << 63;
/// Signed rank magnitude of IEEE-754 `f64::INFINITY` (`0x7FF0_0000_0000_0000`).
const INF_RANK: i64 = 0x7FF0_0000_0000_0000;

/// `O(1)` bit-exact equivalent of applying [`f64::next_down`] `k` times.
///
/// Uses the signed-magnitude ↔ monotonic signed-rank bijection (Lean
/// `IrQuadratureAndIntervalIdentities.nextDownN_eq_iterate`), matching `k` iterated calls
/// to `f64::next_down` bit-for-bit on every `f64` bit pattern including `+0.0`/`-0.0`
/// crossing (`+5e-324 → +0.0 → -5e-324`), subnormals, `±f64::MAX → ±inf`, `±inf`, and `NaN`.
#[inline]
#[must_use]
pub fn next_down_n(x: f64, k: u32) -> f64 {
    if k == 0 || x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    // High bit is cleared, so the magnitude fits non-negatively in `i64` (<= INF_RANK).
    let mag = (bits & !SIGN_BIT).cast_signed();
    let rank = if (bits & SIGN_BIT) != 0 { -mag } else { mag };
    let next_rank = (rank - i64::from(k)).max(-INF_RANK);
    let next_bits = if next_rank < 0 {
        SIGN_BIT | next_rank.unsigned_abs()
    } else {
        next_rank.unsigned_abs()
    };
    f64::from_bits(next_bits)
}

/// `O(1)` bit-exact equivalent of applying [`f64::next_up`] `k` times.
///
/// Uses the signed-magnitude ↔ monotonic signed-rank bijection (Lean
/// `IrQuadratureAndIntervalIdentities.nextUpN_eq_iterate`), matching `k` iterated calls to
/// `f64::next_up` bit-for-bit on every `f64` bit pattern including `-0.0`/`+0.0` crossing
/// (`-5e-324 → -0.0 → +5e-324`), subnormals, `±f64::MAX → ±inf`, `±inf`, and `NaN`.
#[inline]
#[must_use]
pub fn next_up_n(x: f64, k: u32) -> f64 {
    if k == 0 || x.is_nan() {
        return x;
    }
    let bits = x.to_bits();
    // High bit is cleared, so the magnitude fits non-negatively in `i64` (<= INF_RANK).
    let mag = (bits & !SIGN_BIT).cast_signed();
    let rank = if (bits & SIGN_BIT) != 0 { -mag } else { mag };
    let next_rank = (rank + i64::from(k)).min(INF_RANK);
    let next_bits = if next_rank > 0 {
        next_rank.unsigned_abs()
    } else {
        SIGN_BIT | next_rank.unsigned_abs()
    };
    f64::from_bits(next_bits)
}

#[inline]
fn down(x: f64, k: u32) -> f64 {
    next_down_n(x, k)
}

#[inline]
fn up(x: f64, k: u32) -> f64 {
    next_up_n(x, k)
}

#[inline]
fn special_down(x: f64) -> f64 {
    down(x, SPECIAL_ULPS) - SPECIAL_ABS_SLACK
}

#[inline]
fn special_up(x: f64) -> f64 {
    up(x, SPECIAL_ULPS) + SPECIAL_ABS_SLACK
}

/// Product of two bounds treating `0 * inf` as `0` (the limit that keeps enclosures sound).
#[inline]
fn bound_mul(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 { 0.0 } else { a * b }
}

/// Sound closed interval `[lo, hi]` with `lo <= hi`, possibly unbounded, never `NaN`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    /// Guaranteed lower bound.
    pub lo: f64,
    /// Guaranteed upper bound.
    pub hi: f64,
}

impl Interval {
    /// The whole extended real line.
    pub const ENTIRE: Self = Self {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
    };

    /// Validated constructor rejecting `NaN` endpoints and empty intervals (`lo > hi`).
    ///
    /// # Errors
    /// Returns [`IrError::InvalidInterval`] for empty or `NaN` intervals.
    pub fn new(lo: f64, hi: f64) -> IrResult<Self> {
        if lo.is_nan() || hi.is_nan() {
            return Err(IrError::InvalidInterval(format!(
                "NaN endpoint [{lo}, {hi}]"
            )));
        }
        if lo > hi {
            return Err(IrError::InvalidInterval(format!(
                "empty interval [{lo}, {hi}]"
            )));
        }
        if lo == f64::INFINITY || hi == f64::NEG_INFINITY {
            return Err(IrError::InvalidInterval(format!(
                "interval [{lo}, {hi}] contains no real"
            )));
        }
        Ok(Self { lo, hi })
    }

    /// Degenerate point interval.
    #[must_use]
    pub const fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }

    /// Repair `NaN` endpoints produced by indeterminate forms to the widest sound bound.
    #[inline]
    fn sanitize(lo: f64, hi: f64) -> Self {
        let lo = if lo.is_nan() { f64::NEG_INFINITY } else { lo };
        let hi = if hi.is_nan() { f64::INFINITY } else { hi };
        if lo > hi {
            Self::ENTIRE
        } else {
            Self { lo, hi }
        }
    }

    /// Width `hi - lo` (rounded up).
    #[must_use]
    pub fn width(&self) -> f64 {
        (self.hi - self.lo).next_up()
    }

    /// Midpoint (finite whenever one endpoint is finite).
    #[must_use]
    pub fn mid(&self) -> f64 {
        match (self.lo.is_finite(), self.hi.is_finite()) {
            (true, true) => 0.5 * self.lo + 0.5 * self.hi,
            (true, false) => self.lo,
            (false, true) => self.hi,
            (false, false) => 0.0,
        }
    }

    /// `true` if `x` lies in the interval.
    #[must_use]
    pub fn contains(&self, x: f64) -> bool {
        self.lo <= x && x <= self.hi
    }

    /// `true` if `other` is a subset.
    #[must_use]
    pub fn contains_interval(&self, other: &Self) -> bool {
        self.lo <= other.lo && other.hi <= self.hi
    }

    /// Convex hull of two intervals.
    #[must_use]
    pub fn hull(&self, other: &Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// Intersection, `None` when disjoint.
    #[must_use]
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        (lo <= hi).then_some(Self { lo, hi })
    }

    /// Widen symmetrically by an absolute amount (outward rounded).
    #[must_use]
    pub fn widen(&self, eps: f64) -> Self {
        Self {
            lo: (self.lo - eps).next_down(),
            hi: (self.hi + eps).next_up(),
        }
    }

    /// Tight outward-rounded square.
    #[must_use]
    pub fn square(&self) -> Self {
        let a = bound_mul(self.lo, self.lo);
        let b = bound_mul(self.hi, self.hi);
        let hi = a.max(b).next_up();
        let lo = if self.lo <= 0.0 && self.hi >= 0.0 {
            0.0
        } else {
            a.min(b).next_down().max(0.0)
        };
        Self { lo, hi }
    }

    /// Outward-rounded reciprocal; `ENTIRE` if the interval contains zero.
    #[must_use]
    pub fn reciprocal(&self) -> Self {
        if self.lo <= 0.0 && self.hi >= 0.0 {
            return Self::ENTIRE;
        }
        Self::sanitize((1.0 / self.hi).next_down(), (1.0 / self.lo).next_up())
    }

    fn monotone_inc(
        self,
        f: impl Fn(f64) -> f64,
        lo_adj: impl Fn(f64) -> f64,
        hi_adj: impl Fn(f64) -> f64,
    ) -> Self {
        Self::sanitize(lo_adj(f(self.lo)), hi_adj(f(self.hi)))
    }

    /// Enclosure of `sin` (`is_cos = false`) or `cos` (`is_cos = true`) via critical points.
    fn trig(self, is_cos: bool) -> Self {
        if !(self.lo.is_finite() && self.hi.is_finite()) || self.hi - self.lo >= TAU {
            return Self { lo: -1.0, hi: 1.0 };
        }
        let f = |x: f64| if is_cos { x.cos() } else { x.sin() };
        let a = f(self.lo);
        let b = f(self.hi);
        // ULP slack plus one absolute epsilon (results near zero crossings).
        let mut out_lo = down(a.min(b), TRANSCENDENTAL_ULPS) - f64::EPSILON;
        let mut out_hi = up(a.max(b), TRANSCENDENTAL_ULPS) + f64::EPSILON;
        // Critical points: sin at pi/2 + k pi, cos at k pi; even k is a maximum.
        let offset = if is_cos { 0.0 } else { FRAC_PI_2 };
        let slack = 1e-12 * (1.0 + self.lo.abs().max(self.hi.abs()));
        let k_start = ((self.lo - slack - offset) / PI).floor();
        let k_end = ((self.hi + slack - offset) / PI).ceil();
        let mut k = k_start;
        while k <= k_end {
            let c = offset + k * PI;
            if c >= self.lo - slack && c <= self.hi + slack {
                if k.rem_euclid(2.0) < 0.5 {
                    out_hi = 1.0;
                } else {
                    out_lo = -1.0;
                }
            }
            k += 1.0;
        }
        Self {
            lo: out_lo.max(-1.0),
            hi: out_hi.min(1.0),
        }
    }

    /// Outward-rounded `lgamma` enclosure for `lo > 0` (convex with minimum at `x*`).
    fn lgamma_enclosure(self) -> Self {
        const X_MIN: f64 = 1.461_632_144_968_362_2;
        const LGAMMA_MIN: f64 = -0.121_486_290_535_849_6;
        if !(self.lo > 0.0) {
            return Self::ENTIRE;
        }
        let a = special::lgamma(self.lo);
        let b = special::lgamma(self.hi);
        if self.hi <= X_MIN {
            Self::sanitize(special_down(b), special_up(a))
        } else if self.lo >= X_MIN {
            Self::sanitize(special_down(a), special_up(b))
        } else {
            Self::sanitize(special_down(LGAMMA_MIN), special_up(a.max(b)))
        }
    }

    fn polygamma_enclosure(self, n: u32) -> Self {
        if !(self.lo > 0.0) {
            return Self::ENTIRE;
        }
        let a = special::polygamma(n, self.lo);
        let b = special::polygamma(n, self.hi);
        // psi^{(0)} increasing; psi^{(n)} decreasing for odd n, increasing for even n >= 2.
        let (lo, hi) = if n % 2 == 1 { (b, a) } else { (a, b) };
        let rel = 1e-13;
        Self::sanitize(
            special_down(lo) - rel * lo.abs(),
            special_up(hi) + rel * hi.abs(),
        )
    }
}

impl Add for Interval {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if self.lo == 0.0 && self.hi == 0.0 && rhs.lo == 0.0 && rhs.hi == 0.0 {
            return Self::point(0.0);
        }
        Self::sanitize((self.lo + rhs.lo).next_down(), (self.hi + rhs.hi).next_up())
    }
}

impl Sub for Interval {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        if self.lo == 0.0 && self.hi == 0.0 && rhs.lo == 0.0 && rhs.hi == 0.0 {
            return Self::point(0.0);
        }
        Self::sanitize((self.lo - rhs.hi).next_down(), (self.hi - rhs.lo).next_up())
    }
}

impl Mul for Interval {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        if (self.lo == 0.0 && self.hi == 0.0) || (rhs.lo == 0.0 && rhs.hi == 0.0) {
            return Self::point(0.0);
        }
        let p = [
            bound_mul(self.lo, rhs.lo),
            bound_mul(self.lo, rhs.hi),
            bound_mul(self.hi, rhs.lo),
            bound_mul(self.hi, rhs.hi),
        ];
        let lo = p.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self::sanitize(lo.next_down(), hi.next_up())
    }
}

impl Div for Interval {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        if rhs.lo <= 0.0 && rhs.hi >= 0.0 {
            return Self::ENTIRE;
        }
        if self.lo == 0.0 && self.hi == 0.0 {
            return Self::point(0.0);
        }
        let p = [
            self.lo / rhs.lo,
            self.lo / rhs.hi,
            self.hi / rhs.lo,
            self.hi / rhs.hi,
        ];
        if p.iter().any(|x| x.is_nan()) {
            return Self::ENTIRE;
        }
        let lo = p.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self::sanitize(lo.next_down(), hi.next_up())
    }
}

impl Neg for Interval {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }
}

impl Real for Interval {
    fn cst(x: f64) -> Self {
        Self::point(x)
    }
    fn value(&self) -> f64 {
        self.mid()
    }
    fn lower(&self) -> f64 {
        self.lo
    }
    fn upper(&self) -> f64 {
        self.hi
    }
    fn is_enclosure() -> bool {
        true
    }
    fn widen_abs(&self, eps: f64) -> Self {
        self.widen(eps)
    }
    fn sq(&self) -> Self {
        self.square()
    }
    fn abs_val(&self) -> Self {
        if self.lo >= 0.0 {
            *self
        } else if self.hi <= 0.0 {
            Self {
                lo: -self.hi,
                hi: -self.lo,
            }
        } else {
            Self {
                lo: 0.0,
                hi: (-self.lo).max(self.hi),
            }
        }
    }
    fn exp(&self) -> Self {
        self.monotone_inc(
            f64::exp,
            |x| down(x, TRANSCENDENTAL_ULPS).max(0.0),
            |x| up(x, TRANSCENDENTAL_ULPS),
        )
    }
    fn ln(&self) -> Self {
        if self.hi < 0.0 {
            return Self::ENTIRE;
        }
        let lo = if self.lo <= 0.0 {
            f64::NEG_INFINITY
        } else {
            down(self.lo.ln(), TRANSCENDENTAL_ULPS)
        };
        let hi = if self.hi == 0.0 {
            f64::NEG_INFINITY
        } else {
            up(self.hi.ln(), TRANSCENDENTAL_ULPS)
        };
        Self::sanitize(lo, hi)
    }
    fn sqrt(&self) -> Self {
        if self.hi < 0.0 {
            return Self::ENTIRE;
        }
        // IEEE-754 sqrt is correctly rounded: one ULP outward suffices.
        Self::sanitize(
            self.lo.max(0.0).sqrt().next_down().max(0.0),
            self.hi.sqrt().next_up(),
        )
    }
    fn sin(&self) -> Self {
        self.trig(false)
    }
    fn cos(&self) -> Self {
        self.trig(true)
    }
    fn atan(&self) -> Self {
        let hi_bound = core::f64::consts::FRAC_PI_2.next_up();
        let lo_bound = (-core::f64::consts::FRAC_PI_2).next_down();
        self.monotone_inc(
            f64::atan,
            |x| down(x, TRANSCENDENTAL_ULPS).max(lo_bound),
            |x| up(x, TRANSCENDENTAL_ULPS).min(hi_bound),
        )
    }
    fn ln_1p(&self) -> Self {
        if self.hi < -1.0 {
            return Self::ENTIRE;
        }
        let lo = if self.lo <= -1.0 {
            f64::NEG_INFINITY
        } else {
            down(self.lo.ln_1p(), TRANSCENDENTAL_ULPS)
        };
        Self::sanitize(lo, up(self.hi.ln_1p(), TRANSCENDENTAL_ULPS))
    }
    fn exp_m1(&self) -> Self {
        self.monotone_inc(
            f64::exp_m1,
            |x| down(x, TRANSCENDENTAL_ULPS).max(-1.0),
            |x| up(x, TRANSCENDENTAL_ULPS),
        )
    }
    fn powi(&self, n: i32) -> Self {
        match n {
            0 => Self::point(1.0),
            1 => *self,
            n if n < 0 => self.powi(-n).reciprocal(),
            n if n % 2 == 0 => {
                let s = self.square();
                if n == 2 { s } else { s.powi(n / 2) }
            }
            n => *self * self.square().powi((n - 1) / 2),
        }
    }
    fn softplus(&self) -> Self {
        self.monotone_inc(special::softplus, |x| special_down(x).max(0.0), special_up)
    }
    fn sigmoid(&self) -> Self {
        self.monotone_inc(
            special::sigmoid,
            |x| special_down(x).max(0.0),
            |x| special_up(x).min(1.0),
        )
    }
    fn erf(&self) -> Self {
        self.monotone_inc(
            special::erf,
            |x| special_down(x).max(-1.0),
            |x| special_up(x).min(1.0),
        )
    }
    fn erfcx_nonneg(&self) -> Self {
        if self.hi < 0.0 {
            return Self::ENTIRE;
        }
        // erfcx is strictly decreasing on [0, +inf).
        let lo_arg = self.lo.max(0.0);
        let lo = special_down(special::erfcx_nonneg(self.hi)).max(0.0);
        let hi = special_up(special::erfcx_nonneg(lo_arg));
        Self::sanitize(lo, hi)
    }
    fn normal_lcdf(&self) -> Self {
        // ln Phi is increasing; endpoint enclosures with relative slack (the f64 kernel
        // is accurate to a few ULPs, and the tail branch is a convergent CF in log space).
        self.monotone_inc(
            special::normal_lcdf,
            |x| (special_down(x) - 1e-13 * x.abs().max(1.0)).min(0.0),
            |x| special_up(x) + 1e-13 * x.abs().max(1.0),
        )
    }
    fn lgamma(&self) -> Self {
        self.lgamma_enclosure()
    }
    fn bessel_ive(&self, n: i32) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() {
            return Self::ENTIRE;
        }
        let nu = n.unsigned_abs();
        if self.lo >= 0.0 {
            let (flo, dlo, _) = special::bessel_ive_int_derivs(n, self.lo);
            if self.lo >= self.hi {
                let lo = special_down(flo).max(0.0);
                let hi = special_up(flo).min(1.0);
                return Self::sanitize(lo, hi);
            }
            let (fhi, dhi, _) = special::bessel_ive_int_derivs(n, self.hi);
            // `ive(0, x)` is strictly decreasing on `[0, +inf)`; for `nu >= 1`, `ive(nu, x)` is
            // unimodal on `[0, +inf)` with `f'(x) > 0` for `0 < x < x*` and `f'(x) < 0` for `x > x*`.
            if nu == 0 || (self.lo > 0.0 && dlo < 0.0) {
                let lo = special_down(fhi).max(0.0);
                let hi = special_up(flo).min(1.0);
                return Self::sanitize(lo, hi);
            }
            // Strictly increasing ONLY if `hi` is finite with strictly positive derivative
            // (`dhi == 0.0` at huge/infinite `hi` indicates underflow past the peak, not monotone growth!).
            if self.hi.is_finite() && dhi > 0.0 && fhi >= flo {
                let lo = special_down(flo).max(0.0);
                let hi = special_up(fhi).min(1.0);
                return Self::sanitize(lo, hi);
            }
            let lo = special_down(flo.min(fhi)).max(0.0);
            return Self::sanitize(lo, 1.0);
        }
        if self.hi <= 0.0 {
            let pos = Self::sanitize(-self.hi, -self.lo).bessel_ive(n);
            return if (nu & 1) == 0 { pos } else { -pos };
        }
        // Interval straddles `0.0`: split into `[-lo, 0]` and `[0, hi]` and take exact hull.
        let pos = Self::sanitize(0.0, self.hi).bessel_ive(n);
        let neg_mag = Self::sanitize(0.0, -self.lo).bessel_ive(n);
        if (nu & 1) == 0 {
            Self::sanitize(pos.lo.min(neg_mag.lo), pos.hi.max(neg_mag.hi))
        } else {
            Self::sanitize((-neg_mag.hi).min(pos.lo), pos.hi.max(-neg_mag.lo))
        }
    }
    fn polygamma(&self, n: u32) -> Self {
        self.polygamma_enclosure(n)
    }
    fn assert_pos_finite(&self) -> Self {
        if self.lo > 0.0 && self.hi.is_finite() {
            Self::point(0.0)
        } else {
            Self::ENTIRE
        }
    }
    fn fmax(a: &Self, b: &Self) -> Self {
        if a.lo.is_nan() || a.hi.is_nan() || b.lo.is_nan() || b.hi.is_nan() {
            return Self::ENTIRE;
        }
        Self::sanitize(a.lo.max(b.lo), a.hi.max(b.hi))
    }
    fn fmin(a: &Self, b: &Self) -> Self {
        if a.lo.is_nan() || a.hi.is_nan() || b.lo.is_nan() || b.hi.is_nan() {
            return Self::ENTIRE;
        }
        Self::sanitize(a.lo.min(b.lo), a.hi.min(b.hi))
    }
    fn select_cmp(
        cmp: crate::density_builder::BranchCmp,
        lhs: &Self,
        rhs: &Self,
        then_v: &Self,
        else_v: &Self,
    ) -> Self {
        let cmp = crate::array_map::CmpOp::from(cmp);
        if lhs.lo.is_nan() || lhs.hi.is_nan() || rhs.lo.is_nan() || rhs.hi.is_nan() {
            return Self::ENTIRE;
        }
        if cmp.definitely_true(lhs.lo, lhs.hi, rhs.lo, rhs.hi) {
            *then_v
        } else if cmp.definitely_false(lhs.lo, lhs.hi, rhs.lo, rhs.hi) {
            *else_v
        } else if then_v.lo.is_nan()
            || then_v.hi.is_nan()
            || else_v.lo.is_nan()
            || else_v.hi.is_nan()
        {
            Self::ENTIRE
        } else {
            Self::sanitize(then_v.lo.min(else_v.lo), then_v.hi.max(else_v.hi))
        }
    }
    fn log_add_exp(a: &Self, b: &Self) -> Self {
        Self::logsumexp(&[*a, *b])
    }
    fn logsumexp(xs: &[Self]) -> Self {
        if xs.is_empty() {
            return Self::point(f64::NEG_INFINITY);
        }
        let (mut at_lo, mut m_lo) = (0_usize, f64::NEG_INFINITY);
        let (mut at_hi, mut m_hi) = (0_usize, f64::NEG_INFINITY);
        for (i, x) in xs.iter().enumerate() {
            if x.lo.is_nan() || x.hi.is_nan() {
                return Self::ENTIRE;
            }
            if x.lo > m_lo {
                (at_lo, m_lo) = (i, x.lo);
            }
            if x.hi > m_hi {
                (at_hi, m_hi) = (i, x.hi);
            }
        }
        // Directed outward rounding at every intermediate step so many small terms
        // cannot round away in round-to-nearest accumulation and break enclosure.
        let lo = if m_lo.is_finite() {
            let mut s_lo = 0.0_f64;
            for x in xs[..at_lo].iter().chain(&xs[at_lo + 1..]) {
                if x.lo == f64::NEG_INFINITY {
                    continue;
                }
                let d_lo = down(x.lo - m_lo, 1);
                let t_lo = down(d_lo.exp(), TRANSCENDENTAL_ULPS).max(0.0);
                if t_lo > 0.0 {
                    s_lo = down(s_lo + t_lo, 1).max(0.0);
                }
            }
            let log_term = down(s_lo.ln_1p(), TRANSCENDENTAL_ULPS);
            down(m_lo + log_term, 1) - SPECIAL_ABS_SLACK
        } else {
            m_lo
        };
        let hi = if m_hi.is_finite() {
            let mut s_hi = 0.0_f64;
            for x in xs[..at_hi].iter().chain(&xs[at_hi + 1..]) {
                if x.hi == f64::NEG_INFINITY {
                    continue;
                }
                let d_hi = up(x.hi - m_hi, 1);
                // Even if `d_hi.exp()` underflows to `0.0`, `up(0.0, k)` returns a
                // positive subnormal that strictly upper-bounds the true positive exp.
                let t_hi = up(d_hi.exp(), TRANSCENDENTAL_ULPS);
                if t_hi > 0.0 {
                    s_hi = up(s_hi + t_hi, 1);
                }
            }
            let log_term = up(s_hi.ln_1p(), TRANSCENDENTAL_ULPS);
            up(m_hi + log_term, 1) + SPECIAL_ABS_SLACK
        } else {
            m_hi
        };
        Self::sanitize(lo, hi)
    }
    fn wiener_log_g(u: &Self, w: &Self) -> IrResult<Self> {
        Ok(wiener::log_g_series::<Self>(u, w, false)?[0])
    }
    fn wiener_log_g_derivs(u: &Self, w: &Self) -> IrResult<BivariateDerivs<Self>> {
        wiener::log_g_series::<Self>(u, w, true)
    }
    fn opaque_eval(leaf: &dyn OpaqueDensity, label: &str, args: &[Self]) -> IrResult<Self> {
        leaf.interval(args)
            .ok_or_else(|| IrError::SemanticsUnavailable {
                semantics: "interval",
                factor: label.to_string(),
                reason: "opaque leaf provides no interval extension".into(),
            })
    }
}

/// Value, gradient, and Hessian diagonal of a log-density at one point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TaylorJet2 {
    /// Log-density value.
    pub val: f64,
    /// Gradient with respect to the unconstrained coordinates.
    pub grad: Vec<f64>,
    /// Diagonal of the Hessian with respect to the unconstrained coordinates.
    pub hess_diag: Vec<f64>,
}

/// Which quantity a [`RayTaylor1`] models along the ray.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RayQuantity {
    /// `f(x + s v)` — the log-density itself.
    Value,
    /// `d/ds f(x + s v)` — the directional derivative (PDMP event-rate ingredient).
    Slope,
}

/// First-order Taylor model along a ray segment `x + s v`, `s in [0, h]`:
///
/// `q(s) in c0 + c1 * s + rem` for every `s in [0, h]`,
///
/// where `q` is the modelled [`RayQuantity`]. `rem` absorbs the Lagrange remainder (from an
/// interval enclosure of the second directional derivative over the whole segment) **and**
/// all rounding of `c0`, `c1`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RayTaylor1 {
    /// Constant coefficient.
    pub c0: f64,
    /// Linear coefficient.
    pub c1: f64,
    /// Remainder enclosure valid uniformly on `[0, h]`.
    pub rem: Interval,
    /// Segment length `h` on which the model is valid.
    pub h: f64,
    /// Modelled quantity.
    pub quantity: RayQuantity,
}

impl RayTaylor1 {
    /// Build a model from the point jet at `s = 0` and the segment jet over `s in [0, h]`
    /// (both seeded along `v`, as produced by [`crate::graph::FactorGraph::eval_ray_jet`]).
    #[must_use]
    pub fn from_jets(
        at_zero: &Jet2<Interval>,
        over_segment: &Jet2<Interval>,
        h: f64,
        quantity: RayQuantity,
    ) -> Self {
        let s_range = Interval { lo: 0.0, hi: h };
        match quantity {
            RayQuantity::Value => {
                let c0 = at_zero.v.mid();
                let c1 = at_zero.d.mid();
                let rem = (at_zero.v - Interval::point(c0))
                    + (at_zero.d - Interval::point(c1)) * s_range
                    + over_segment.dd * s_range.square() * Interval::point(0.5);
                Self {
                    c0,
                    c1,
                    rem,
                    h,
                    quantity,
                }
            }
            RayQuantity::Slope => {
                let c0 = at_zero.d.mid();
                let c1 = at_zero.dd.mid();
                let rem = (at_zero.d - Interval::point(c0))
                    + (over_segment.dd - Interval::point(c1)) * s_range;
                Self {
                    c0,
                    c1,
                    rem,
                    h,
                    quantity,
                }
            }
        }
    }

    /// Sound enclosure of the modelled quantity for `s in [s_lo, s_hi] ⊆ [0, h]`.
    ///
    /// # Errors
    /// Returns [`IrError::InvalidInterval`] if the sub-range leaves `[0, h]`.
    pub fn enclose(&self, s_lo: f64, s_hi: f64) -> IrResult<Interval> {
        if !(0.0 <= s_lo && s_lo <= s_hi && s_hi <= self.h) {
            return Err(IrError::InvalidInterval(format!(
                "sub-range [{s_lo}, {s_hi}] not inside [0, {}]",
                self.h
            )));
        }
        let s = Interval { lo: s_lo, hi: s_hi };
        Ok(Interval::point(self.c0) + Interval::point(self.c1) * s + self.rem)
    }

    /// Upper bound of the modelled quantity on the whole segment.
    #[must_use]
    pub fn upper_bound(&self) -> f64 {
        self.enclose(0.0, self.h).map_or(f64::INFINITY, |i| i.hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift for test sampling.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next()
        }
    }

    fn random_interval(r: &mut Rng, lo: f64, hi: f64) -> Interval {
        let a = r.range(lo, hi);
        let b = r.range(lo, hi);
        Interval {
            lo: a.min(b),
            hi: a.max(b),
        }
    }

    fn sample_points(r: &mut Rng, i: &Interval, n: usize) -> Vec<f64> {
        let mut v = vec![i.lo, i.hi, i.mid()];
        for _ in 0..n {
            v.push(r.range(i.lo, i.hi));
        }
        v
    }

    #[test]
    fn constructor_rejects_empty_and_nan() {
        assert!(Interval::new(1.0, 0.0).is_err());
        assert!(Interval::new(f64::NAN, 0.0).is_err());
        assert!(Interval::new(f64::INFINITY, f64::INFINITY).is_err());
        assert!(Interval::new(-1.0, 2.0).is_ok());
    }

    #[test]
    fn elementary_ops_contain_pointwise_results() {
        let mut r = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..400 {
            let a = random_interval(&mut r, -3.0, 3.0);
            let b = random_interval(&mut r, -3.0, 3.0);
            let p = random_interval(&mut r, 0.05, 6.0);
            let xs = sample_points(&mut r, &a, 12);
            let ys = sample_points(&mut r, &b, 12);
            let ps = sample_points(&mut r, &p, 12);
            for (&x, &y) in xs.iter().zip(&ys) {
                assert!((a + b).contains(x + y));
                assert!((a - b).contains(x - y));
                assert!((a * b).contains(x * y));
                if !(b.lo <= 0.0 && b.hi >= 0.0) {
                    assert!((a / b).contains(x / y));
                }
                assert!(a.exp().contains(x.exp()));
                assert!(a.sin().contains(x.sin()), "sin {a:?} at {x}");
                assert!(a.cos().contains(x.cos()), "cos {a:?} at {x}");
                assert!(Real::sigmoid(&a).contains(special::sigmoid(x)));
                assert!(Real::softplus(&a).contains(special::softplus(x)));
                assert!(Real::erf(&a).contains(special::erf(x)));
                assert!(a.powi(3).contains(x.powi(3)));
                assert!(a.powi(2).contains(x.powi(2)));
                assert!(a.powi(4).contains(x.powi(4)));
                assert!(a.exp_m1().contains(x.exp_m1()));
            }
            for &x in &ps {
                assert!(p.ln().contains(x.ln()));
                assert!(p.sqrt().contains(x.sqrt()));
                assert!(
                    Real::lgamma(&p).contains(special::lgamma(x)),
                    "lgamma {p:?} {x}"
                );
                assert!(Real::polygamma(&p, 0).contains(special::digamma(x)));
                assert!(Real::polygamma(&p, 1).contains(special::polygamma(1, x)));
                assert!(p.powi(-2).contains(x.powi(-2)));
                assert!(p.ln_1p().contains(x.ln_1p()));
            }
        }
    }

    #[test]
    fn logsumexp_enclosure() {
        let a = Interval { lo: -1.0, hi: 0.5 };
        let b = Interval { lo: 2.0, hi: 2.25 };
        let e = Interval::logsumexp(&[a, b]);
        for x in [-1.0, 0.0, 0.5] {
            for y in [2.0, 2.1, 2.25] {
                assert!(e.contains(special::log_sum_exp(&[x, y])));
            }
        }
    }

    #[test]
    fn composite_factor_containment() {
        // Normal log-density with interval mean and log-scale, checked pointwise.
        let mut r = Rng(42);
        for _ in 0..200 {
            let x = random_interval(&mut r, -2.0, 2.0);
            let mu = random_interval(&mut r, -1.0, 1.0);
            let ls = random_interval(&mut r, -1.0, 1.0);
            let f = |x: Interval, mu: Interval, ls: Interval| {
                let z = (x - mu) / ls.exp();
                -(z.square() * Interval::point(0.5)) - ls - Interval::point(special::HALF_LN_2PI)
            };
            let e = f(x, mu, ls);
            for _ in 0..20 {
                let (xx, mm, ll) = (
                    r.range(x.lo, x.hi),
                    r.range(mu.lo, mu.hi),
                    r.range(ls.lo, ls.hi),
                );
                let v = -0.5 * ((xx - mm) / ll.exp()).powi(2) - ll - special::HALF_LN_2PI;
                assert!(e.contains(v));
            }
        }
    }

    #[test]
    fn atan_enclosure() {
        // `FRAC_PI_2` in IEEE-754 f64 rounds down below exact pi/2, so outward rounding at
        // extreme positive/negative inputs and [-inf, +inf] must strictly enclose +-FRAC_PI_2.
        let huge_pos = Interval::new(1e20, 1e20).unwrap().atan();
        assert!(
            huge_pos.hi > core::f64::consts::FRAC_PI_2,
            "huge_pos={huge_pos:?} must exceed FRAC_PI_2 to contain exact atan(1e20)"
        );
        assert!(huge_pos.contains(1e20_f64.atan()));

        let huge_neg = Interval::new(-1e20, -1e20).unwrap().atan();
        assert!(
            huge_neg.lo < -core::f64::consts::FRAC_PI_2,
            "huge_neg={huge_neg:?} must be strictly below -FRAC_PI_2"
        );
        assert!(huge_neg.contains((-1e20_f64).atan()));

        let entire = Interval::ENTIRE.atan();
        assert!(entire.lo < -core::f64::consts::FRAC_PI_2);
        assert!(entire.hi > core::f64::consts::FRAC_PI_2);

        let mut r = Rng(123);
        for _ in 0..200 {
            let iv = random_interval(&mut r, -50.0, 50.0);
            let e = iv.atan();
            for _ in 0..10 {
                let x = r.range(iv.lo, iv.hi);
                assert!(e.contains(x.atan()), "iv={iv:?} x={x} e={e:?}");
            }
        }
    }

    #[test]
    fn ray_taylor_model_contains_samples() {
        // f(s) = sin(1 + 2s) * exp(0.3 s) on [0, 0.7].
        let f = |s: Jet2<Interval>| (s.scale(2.0).add_f(1.0)).sin() * s.scale(0.3).exp();
        let h = 0.7;
        let at0 = f(Jet2::seed(Interval::point(0.0), Interval::point(1.0)));
        let seg = f(Jet2::seed(
            Interval { lo: 0.0, hi: h },
            Interval::point(1.0),
        ));
        for q in [RayQuantity::Value, RayQuantity::Slope] {
            let m = RayTaylor1::from_jets(&at0, &seg, h, q);
            for i in 0..=100 {
                let s = h * f64::from(i) / 100.0;
                let val = (1.0 + 2.0 * s).sin() * (0.3 * s).exp();
                let slope = 2.0 * (1.0 + 2.0 * s).cos() * (0.3 * s).exp() + 0.3 * val;
                let truth = if q == RayQuantity::Value { val } else { slope };
                let e = m.enclose(s, s).unwrap();
                assert!(e.contains(truth), "{q:?} s={s} {e:?} {truth}");
            }
        }
    }

    #[test]
    fn bessel_ive_interval_enclosure_soundness() {
        // P0 regression: `[0, +inf]` and `[0, 1e300]` for nu >= 1 must enclose the unimodal peak!
        let intervals = [
            Interval {
                lo: 0.0,
                hi: f64::INFINITY,
            },
            Interval { lo: 0.0, hi: 1e300 },
            Interval { lo: 0.0, hi: 10.0 },
            Interval {
                lo: 5.0,
                hi: f64::INFINITY,
            },
            Interval::ENTIRE,
            Interval {
                lo: -10.0,
                hi: 10.0,
            },
            Interval { lo: -5.0, hi: -0.5 },
            Interval { lo: -5.0, hi: 0.0 },
            Interval { lo: 0.5, hi: 2.0 },
            Interval { lo: 0.0, hi: 0.0 },
        ];
        let samples = [
            -1e10_f64, -100.0, -10.0, -5.0, -2.5, -1.5, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 1.545, 2.0,
            5.0, 10.0, 25.0, 100.0, 1e6, 1e100,
        ];
        for n in [0_i32, 1, 2, 5, -1, -2] {
            for iv in intervals {
                let enc = iv.bessel_ive(n);
                assert!(
                    enc.lo <= enc.hi && !enc.lo.is_nan() && !enc.hi.is_nan(),
                    "n={n}, iv={iv:?}: malformed enclosure {enc:?}"
                );
                for &x in &samples {
                    if iv.contains(x) {
                        let y = special::bessel_ive_int(n, x);
                        assert!(
                            enc.contains(y),
                            "n={n}, iv={iv:?}, x={x}: y={y:e} outside enc={enc:?}"
                        );
                    }
                }
            }
        }
    }
}
