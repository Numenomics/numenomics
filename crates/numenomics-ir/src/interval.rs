//! Outward-rounded interval arithmetic and first/second-order Taylor models.
//!
//! * [`Interval`] — sound closed interval `[lo, hi]` (endpoints may be infinite, never `NaN`).
//!   Every arithmetic result is rounded outward with [`f64::next_down`] / [`f64::next_up`];
//!   transcendental functions (whose platform implementations carry no formal ULP
//!   guarantee) are additionally widened by explicit ULP safety slack.
//! * [`TaylorJet2`] — value, gradient, and Hessian diagonal of a log-density at a point.
//! * [`RayTaylor1`] — first-order Taylor model with a rigorous remainder interval along a 1D
//!   ray segment `x + s v`, `s in [0, h]`, consumed by `numenomics-cert-pdmp` thinning bounds.

use core::f64::consts::{FRAC_PI_2, PI, TAU};
use core::ops::{Add, Div, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::graph::OpaqueDensity;
use crate::scalar::{BivariateDerivs, Jet2, Real};
use crate::special;
use crate::wiener;

/// ULP slack applied outward to platform `exp`, `ln`, `ln_1p`, `exp_m1`, `sin`, `cos`.
pub const TRANSCENDENTAL_ULPS: u32 = 8;
/// ULP slack applied outward to the crate's own series-based special functions
/// (`erf`, `lgamma`, `polygamma`, `softplus`, `sigmoid`).
pub const SPECIAL_ULPS: u32 = 64;
/// Additional absolute slack for special functions near their zeros (`lgamma(1) = 0`, ...).
pub const SPECIAL_ABS_SLACK: f64 = 1e-14;

#[inline]
fn down(x: f64, k: u32) -> f64 {
    let mut y = x;
    for _ in 0..k {
        y = y.next_down();
    }
    y
}

#[inline]
fn up(x: f64, k: u32) -> f64 {
    let mut y = x;
    for _ in 0..k {
        y = y.next_up();
    }
    y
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
    fn polygamma(&self, n: u32) -> Self {
        self.polygamma_enclosure(n)
    }
    fn log_add_exp(a: &Self, b: &Self) -> Self {
        Self::logsumexp(&[*a, *b])
    }
    fn logsumexp(xs: &[Self]) -> Self {
        if xs.is_empty() {
            return Self::point(f64::NEG_INFINITY);
        }
        let los: Vec<f64> = xs.iter().map(|x| x.lo).collect();
        let his: Vec<f64> = xs.iter().map(|x| x.hi).collect();
        let k = TRANSCENDENTAL_ULPS * 2 + u32::try_from(xs.len()).unwrap_or(u32::MAX).min(4096);
        let lo = special::logsumexp(&los);
        let hi = special::logsumexp(&his);
        Self::sanitize(
            down(lo, k) - SPECIAL_ABS_SLACK,
            up(hi, k) + SPECIAL_ABS_SLACK,
        )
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
