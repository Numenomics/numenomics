//! The generic [`Real`] scalar abstraction behind the four evaluation semantics.
//!
//! Every factor log-density in [`crate::graph`] is written **once**, generically over
//! [`Real`], and instantiated with:
//!
//! | Scalar              | Semantics                                                  |
//! |---------------------|------------------------------------------------------------|
//! | `f64`               | `eval_log_density`                                         |
//! | [`Dual<f64>`]       | `eval_log_density_grad` / `eval_subset_grad_coords` (exact first-order; reverse mode per factor where cheaper, else forward mode; Gaussian marginals use an analytic adjoint) |
//! | [`Jet2<f64>`]       | `eval_taylor_jet` (exact forward-mode `f, f', f''` along one direction) |
//! | [`Interval`]        | `eval_interval_enclosure` (outward-rounded)                |
//! | [`Jet2<Interval>`]  | 1D ray Taylor models ([`crate::interval::RayTaylor1`])     |
//!
//! Branches inside generic code must only depend on [`Real::value`] (never on the scalar
//! itself), so that all four instantiations follow the same code path.

use core::fmt::Debug;
use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::array_map::CmpOp;
use crate::density_builder::BranchCmp;
use crate::error::{IrError, IrResult};
use crate::graph::OpaqueDensity;
use crate::wiener;
use numenomics_core::special;

/// Sound sign enclosure `s(x)` for `ive(n, x) = exp(-|x|) * I_n(x)` derivatives:
/// `+1` on `x > 0`, `-1` on `x < 0`, `0` at `x = 0`, `[0, 1]` on `[0, hi]`, `[-1, 0]` on `[lo, 0]`,
/// and `[-1, 1]` when strictly straddling `0`.
fn bessel_sign_enclosure<T: Real>(v: &T) -> T {
    if v.lower() > 0.0 {
        T::cst(1.0)
    } else if v.upper() < 0.0 {
        T::cst(-1.0)
    } else if v.lower() == 0.0 && v.upper() == 0.0 {
        T::cst(0.0)
    } else if v.lower() == 0.0 {
        T::select_cmp(BranchCmp::Gt, v, &T::cst(0.0), &T::cst(1.0), &T::cst(0.0))
    } else if v.upper() == 0.0 {
        T::select_cmp(BranchCmp::Lt, v, &T::cst(0.0), &T::cst(-1.0), &T::cst(0.0))
    } else {
        T::select_cmp(BranchCmp::Ge, v, &T::cst(0.0), &T::cst(1.0), &T::cst(-1.0))
    }
}

/// Ordered derivative tuple `[g, g_u, g_w, g_uu, g_uw, g_ww]` of a bivariate function.
pub type BivariateDerivs<T> = [T; 6];

/// Generic real scalar: `f64`, [`Interval`], or [`Jet2`] over either.
pub trait Real:
    Clone
    + Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Lift a constant.
    fn cst(x: f64) -> Self;
    /// Representative `f64` value (the value itself, a jet's primal, an interval's midpoint).
    fn value(&self) -> f64;
    /// Guaranteed lower bound of the represented value (`value()` for point scalars).
    fn lower(&self) -> f64;
    /// Guaranteed upper bound of the represented value (`value()` for point scalars).
    fn upper(&self) -> f64;
    /// `true` for scalar types whose values are rigorous enclosures (intervals).
    #[must_use]
    fn is_enclosure() -> bool {
        false
    }
    /// `|x|`.
    #[must_use]
    fn abs_val(&self) -> Self;
    /// `e^x`.
    #[must_use]
    fn exp(&self) -> Self;
    /// `ln x`.
    #[must_use]
    fn ln(&self) -> Self;
    /// `sqrt x`.
    #[must_use]
    fn sqrt(&self) -> Self;
    /// `sin x`.
    #[must_use]
    fn sin(&self) -> Self;
    /// `cos x`.
    #[must_use]
    fn cos(&self) -> Self;
    /// `atan x`.
    #[must_use]
    fn atan(&self) -> Self;
    /// `ln(1 + x)`.
    #[must_use]
    fn ln_1p(&self) -> Self;
    /// `e^x - 1`.
    #[must_use]
    fn exp_m1(&self) -> Self;
    /// Integer power.
    #[must_use]
    fn powi(&self, n: i32) -> Self;
    /// Exponentially scaled modified Bessel function `exp(-|x|) * I_n(x)` for integer order `n`.
    #[must_use]
    fn bessel_ive(&self, n: i32) -> Self;
    /// Stable `ln(1 + e^x)`.
    #[must_use]
    fn softplus(&self) -> Self;
    /// Logistic sigmoid.
    #[must_use]
    fn sigmoid(&self) -> Self;
    /// Error function.
    #[must_use]
    fn erf(&self) -> Self;
    /// Scaled complementary error function `exp(x^2) * erfc(x)` for `x >= 0`.
    #[must_use]
    fn erfcx_nonneg(&self) -> Self;
    /// Stable `ln Phi(x)` for the standard normal CDF `Phi` (finite in both tails).
    #[must_use]
    fn normal_lcdf(&self) -> Self;
    /// Stable `ln (1 - Phi(x))`; by the symmetry `1 - Phi(x) = Phi(-x)` this is
    /// `normal_lcdf(-x)` for every scalar semantics.
    #[must_use]
    fn normal_lccdf(&self) -> Self {
        (-self.clone()).normal_lcdf()
    }
    /// Exact IEEE-style maximum `max(a, b)` (propagating `NaN` if either operand is `NaN`;
    /// symmetric subgradient `(0.5, 0.5)` on exact ties).
    #[must_use]
    fn fmax(a: &Self, b: &Self) -> Self {
        let (av, bv) = (a.value(), b.value());
        if av.is_nan() || bv.is_nan() {
            Self::cst(f64::NAN)
        } else if av > bv {
            a.clone()
        } else if bv > av {
            b.clone()
        } else {
            (a.clone() + b.clone()).scale(0.5)
        }
    }
    /// Exact IEEE-style minimum `min(a, b)` (propagating `NaN` if either operand is `NaN`;
    /// symmetric subgradient `(0.5, 0.5)` on exact ties).
    #[must_use]
    fn fmin(a: &Self, b: &Self) -> Self {
        let (av, bv) = (a.value(), b.value());
        if av.is_nan() || bv.is_nan() {
            Self::cst(f64::NAN)
        } else if av < bv {
            a.clone()
        } else if bv < av {
            b.clone()
        } else {
            (a.clone() + b.clone()).scale(0.5)
        }
    }
    /// Piecewise-constant comparison select `if cmp(lhs, rhs) { then_v } else { else_v }`,
    /// returning `NaN` (or sound interval hull for enclosures) when either operand is `NaN` or
    /// the interval comparison is undecided.
    #[must_use]
    fn select_cmp(cmp: BranchCmp, lhs: &Self, rhs: &Self, then_v: &Self, else_v: &Self) -> Self {
        let (av, bv) = (lhs.value(), rhs.value());
        if av.is_nan() || bv.is_nan() {
            Self::cst(f64::NAN)
        } else if CmpOp::from(cmp).eval(av, bv) {
            then_v.clone()
        } else {
            else_v.clone()
        }
    }
    /// Stable `ln (e^a + e^b)` handling `-inf` endpoints and extreme separation cleanly.
    #[must_use]
    #[allow(clippy::float_cmp)]
    fn log_add_exp(a: &Self, b: &Self) -> Self {
        let av = a.value();
        let bv = b.value();
        if av.is_nan() || bv.is_nan() {
            return Self::cst(f64::NAN);
        }
        if av == f64::NEG_INFINITY {
            return b.clone();
        }
        if bv == f64::NEG_INFINITY {
            return a.clone();
        }
        if av == f64::INFINITY || bv == f64::INFINITY {
            return Self::cst(f64::INFINITY);
        }
        if av >= bv {
            a.clone() + (b.clone() - a.clone()).exp().ln_1p()
        } else {
            b.clone() + (a.clone() - b.clone()).exp().ln_1p()
        }
    }
    /// Stable `ln (e^a - e^b)` for `b < a` (Stan `log_diff_exp`), branching only on
    /// `value()` so every semantics (point, dual, jet, interval enclosure) follows the
    /// same exact identity `a + ln(1 - e^{b-a})`.
    #[must_use]
    fn log_diff_exp(a: &Self, b: &Self) -> Self {
        let d = b.clone() - a.clone();
        if d.value() > -core::f64::consts::LN_2 {
            a.clone() + (-d.exp_m1()).ln()
        } else {
            a.clone() + (-d.exp()).ln_1p()
        }
    }
    /// `ln Gamma(x)` for `x > 0`.
    #[must_use]
    fn lgamma(&self) -> Self;
    /// Polygamma `psi^{(n)}(x)` for `x > 0`.
    #[must_use]
    fn polygamma(&self, n: u32) -> Self;
    /// Stable `ln sum_i e^{x_i}`.
    fn logsumexp(xs: &[Self]) -> Self;
    /// Log of the normalized lower-boundary Wiener first-passage density `g(u | w)` at
    /// unit boundary separation and zero drift (see [`crate::wiener`]).
    ///
    /// # Errors
    /// Returns an error when the scalar type cannot provide a sound result.
    fn wiener_log_g(u: &Self, w: &Self) -> IrResult<Self>;
    /// Derivative tuple of `ln g(u | w)`; only base scalars (`f64`, [`Interval`]) implement it.
    ///
    /// # Errors
    /// Defaults to [`IrError::SemanticsUnavailable`].
    fn wiener_log_g_derivs(u: &Self, w: &Self) -> IrResult<BivariateDerivs<Self>> {
        let _ = (u, w);
        Err(IrError::SemanticsUnavailable {
            semantics: "taylor_jet",
            factor: "wiener".into(),
            reason: "nested jets of the Wiener series are not supported".into(),
        })
    }
    /// Evaluate an opaque leaf density at scalar arguments.
    ///
    /// # Errors
    /// Returns [`IrError::SemanticsUnavailable`] when the leaf lacks the needed extension.
    fn opaque_eval(leaf: &dyn OpaqueDensity, label: &str, args: &[Self]) -> IrResult<Self>;

    /// In-place lower Cholesky of a row-major `n x n` SPD matrix.
    ///
    /// # Errors
    /// Returns [`IrError::NotPositiveDefinite`] if a pivot is not certified positive.
    fn cholesky(a: &mut [Self], n: usize) -> IrResult<()> {
        crate::linalg::cholesky_in_place(a, n)
    }
    /// `1 / x`.
    #[must_use]
    fn recip(&self) -> Self {
        Self::cst(1.0) / self.clone()
    }
    /// `x^2`.
    #[must_use]
    fn sq(&self) -> Self {
        self.clone() * self.clone()
    }
    /// `ln sigmoid(x) = -softplus(-x)`.
    #[must_use]
    fn log_sigmoid(&self) -> Self {
        -(-self.clone()).softplus()
    }
    /// `ln(1 + x^2)`, overflow-free across the real line.
    #[must_use]
    fn log1p_sq(&self) -> Self {
        self.sq().ln_1p()
    }
    /// `ln(1 + a^2 / b)` for `b > 0`, overflow-free across the real line.
    #[must_use]
    fn log1p_sq_div(a: &Self, b: &Self) -> Self {
        (a.sq() / b.clone()).ln_1p()
    }
    /// `b - a^2`, using FMA on `f64` to eliminate cancellation when `a^2 ≈ b`.
    #[must_use]
    fn sub_sq(b: &Self, a: &Self) -> Self {
        b.clone() - a.sq()
    }
    /// `b + a^2`, using FMA on `f64`.
    #[must_use]
    fn add_sq(b: &Self, a: &Self) -> Self {
        b.clone() + a.sq()
    }
    /// Branchless positive-finite domain witness: `0.0` when `x > 0` and finite, `NaN` otherwise.
    #[must_use]
    fn assert_pos_finite(&self) -> Self {
        let lo = self.lower();
        let hi = self.upper();
        if lo > 0.0 && hi.is_finite() {
            Self::cst(0.0)
        } else {
            Self::cst(f64::NAN)
        }
    }
    /// Widen an enclosure by `+-eps` (identity for point scalars).
    #[must_use]
    fn widen_abs(&self, eps: f64) -> Self {
        let _ = eps;
        self.clone()
    }
    /// `x + c`.
    #[must_use]
    fn add_f(&self, c: f64) -> Self {
        self.clone() + Self::cst(c)
    }
    /// `c * x`.
    #[must_use]
    fn scale(&self, c: f64) -> Self {
        self.clone() * Self::cst(c)
    }
}

fn opaque_missing(label: &str, semantics: &'static str, what: &str) -> IrError {
    IrError::SemanticsUnavailable {
        semantics,
        factor: label.to_string(),
        reason: format!("opaque leaf provides no {what}"),
    }
}

/// Cancellation-free asymptotic first and second derivatives of `erfcx(x)` for `x >= 15`.
///
/// `erfcx'(x)  ~ -1 / (sqrt(pi) x^2) * sum_{m=0}^{10} (-1)^m (2m+1)!! / (2 x^2)^m`
/// `erfcx''(x) ~  2 / (sqrt(pi) x^3) * sum_{m=0}^{10} (-1)^m (2m+1)!! (m+1) / (2 x^2)^m`
fn erfcx_asymptotic_derivs<T: Real>(x: &T) -> (T, T) {
    let inv_x = x.recip();
    let inv_x2 = inv_x.sq();
    let s = inv_x2.scale(-0.5);
    let mut pow = T::cst(1.0);
    let mut odd_fact = 1.0_f64;
    let mut sum1 = T::cst(1.0);
    let mut sum2 = T::cst(1.0);
    for m in 1_u32..=10 {
        odd_fact *= f64::from(2 * m + 1);
        pow = pow * s.clone();
        let term = pow.scale(odd_fact);
        sum1 = sum1 + term.clone();
        sum2 = sum2 + term.scale(f64::from(m + 1));
    }
    let inv_sqrt_pi = 0.5 * core::f64::consts::FRAC_2_SQRT_PI;
    let f1 = -(sum1 * inv_x2.clone()).scale(inv_sqrt_pi);
    let f2 = (sum2 * inv_x2 * inv_x).scale(core::f64::consts::FRAC_2_SQRT_PI);
    (f1, f2)
}

impl Real for f64 {
    #[inline]
    fn cst(x: f64) -> Self {
        x
    }
    #[inline]
    fn value(&self) -> f64 {
        *self
    }
    #[inline]
    fn lower(&self) -> f64 {
        *self
    }
    #[inline]
    fn upper(&self) -> f64 {
        *self
    }
    #[inline]
    fn abs_val(&self) -> Self {
        f64::abs(*self)
    }
    #[inline]
    fn exp(&self) -> Self {
        f64::exp(*self)
    }
    #[inline]
    fn ln(&self) -> Self {
        f64::ln(*self)
    }
    #[inline]
    fn sqrt(&self) -> Self {
        f64::sqrt(*self)
    }
    #[inline]
    fn sin(&self) -> Self {
        f64::sin(*self)
    }
    #[inline]
    fn cos(&self) -> Self {
        f64::cos(*self)
    }
    #[inline]
    fn atan(&self) -> Self {
        f64::atan(*self)
    }
    #[inline]
    fn ln_1p(&self) -> Self {
        f64::ln_1p(*self)
    }
    #[inline]
    fn log1p_sq(&self) -> Self {
        special::log1p_sq(*self)
    }
    #[inline]
    fn log1p_sq_div(a: &Self, b: &Self) -> Self {
        special::log1p_sq_div(*a, *b)
    }
    #[inline]
    fn sub_sq(b: &Self, a: &Self) -> Self {
        (-*a).mul_add(*a, *b)
    }
    #[inline]
    fn add_sq(b: &Self, a: &Self) -> Self {
        a.mul_add(*a, *b)
    }
    #[inline]
    fn exp_m1(&self) -> Self {
        f64::exp_m1(*self)
    }
    #[inline]
    fn powi(&self, n: i32) -> Self {
        f64::powi(*self, n)
    }
    #[inline]
    fn bessel_ive(&self, n: i32) -> Self {
        special::bessel_ive_int(n, *self)
    }
    #[inline]
    fn softplus(&self) -> Self {
        special::softplus(*self)
    }
    #[inline]
    fn sigmoid(&self) -> Self {
        special::sigmoid(*self)
    }
    #[inline]
    fn erf(&self) -> Self {
        special::erf(*self)
    }
    #[inline]
    fn erfcx_nonneg(&self) -> Self {
        special::erfcx_nonneg(*self)
    }
    #[inline]
    fn normal_lcdf(&self) -> Self {
        special::normal_lcdf(*self)
    }
    #[inline]
    fn log_add_exp(a: &Self, b: &Self) -> Self {
        special::log_add_exp(*a, *b)
    }
    #[inline]
    fn log_diff_exp(a: &Self, b: &Self) -> Self {
        special::log_diff_exp(*a, *b)
    }
    #[inline]
    fn lgamma(&self) -> Self {
        special::lgamma(*self)
    }
    #[inline]
    fn polygamma(&self, n: u32) -> Self {
        special::polygamma(n, *self)
    }
    fn logsumexp(xs: &[Self]) -> Self {
        special::log_sum_exp(xs)
    }
    fn wiener_log_g(u: &Self, w: &Self) -> IrResult<Self> {
        Ok(wiener::log_g_series::<f64>(u, w, false)?[0])
    }
    fn wiener_log_g_derivs(u: &Self, w: &Self) -> IrResult<BivariateDerivs<Self>> {
        wiener::log_g_series::<f64>(u, w, true)
    }
    fn opaque_eval(leaf: &dyn OpaqueDensity, _label: &str, args: &[Self]) -> IrResult<Self> {
        Ok(leaf.log_density(args))
    }
    fn cholesky(a: &mut [Self], n: usize) -> IrResult<()> {
        crate::linalg::cholesky_f64(a, n)
    }
}

/// Univariate second-order forward-mode jet `x(t) = v + d t + dd t^2 / 2 + O(t^3)`.
///
/// `d` and `dd` are the **raw** first and second derivatives along the seeded direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet2<T> {
    /// Primal value.
    pub v: T,
    /// First directional derivative.
    pub d: T,
    /// Second directional derivative.
    pub dd: T,
}

impl<T: Real> Jet2<T> {
    /// Constant jet.
    #[must_use]
    pub fn constant(v: T) -> Self {
        Self {
            v,
            d: T::cst(0.0),
            dd: T::cst(0.0),
        }
    }

    /// Seeded variable `x + t * dir` (first derivative `dir`, zero curvature).
    #[must_use]
    pub fn seed(v: T, dir: T) -> Self {
        Self {
            v,
            d: dir,
            dd: T::cst(0.0),
        }
    }

    /// Apply a scalar function with value `f0`, first derivative `f1`, second derivative `f2`.
    #[must_use]
    pub fn chain(&self, f0: T, f1: T, f2: T) -> Self {
        let d = f1.clone() * self.d.clone();
        let dd = f2 * self.d.sq() + f1 * self.dd.clone();
        Self { v: f0, d, dd }
    }
}

impl<T: Real> Add for Jet2<T> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: self.d + rhs.d,
            dd: self.dd + rhs.dd,
        }
    }
}

impl<T: Real> Sub for Jet2<T> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d: self.d - rhs.d,
            dd: self.dd - rhs.dd,
        }
    }
}

impl<T: Real> Mul for Jet2<T> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let v = self.v.clone() * rhs.v.clone();
        let d = self.d.clone() * rhs.v.clone() + self.v.clone() * rhs.d.clone();
        let dd = self.dd * rhs.v + (self.d * rhs.d).scale(2.0) + self.v * rhs.dd;
        Self { v, d, dd }
    }
}

impl<T: Real> Div for Jet2<T> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        // x / y = x * (1/y); (1/y)' = -y'/y^2, (1/y)'' = 2y'^2/y^3 - y''/y^2.
        let r = rhs.v.recip();
        let r2 = r.sq();
        let inv = rhs.chain(r.clone(), -r2.clone(), (r2 * r).scale(2.0));
        self * inv
    }
}

impl<T: Real> Neg for Jet2<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: -self.d,
            dd: -self.dd,
        }
    }
}

impl<T: Real> Real for Jet2<T> {
    fn cst(x: f64) -> Self {
        Self::constant(T::cst(x))
    }
    fn value(&self) -> f64 {
        self.v.value()
    }
    fn lower(&self) -> f64 {
        self.v.lower()
    }
    fn upper(&self) -> f64 {
        self.v.upper()
    }
    fn is_enclosure() -> bool {
        T::is_enclosure()
    }
    fn abs_val(&self) -> Self {
        let s = self.v.value();
        let (d, dd) = if s > 0.0 {
            (self.d.clone(), self.dd.clone())
        } else if s < 0.0 {
            (-self.d.clone(), -self.dd.clone())
        } else {
            (T::cst(0.0), T::cst(0.0))
        };
        Self {
            v: self.v.abs_val(),
            d,
            dd,
        }
    }
    fn exp(&self) -> Self {
        let e = self.v.exp();
        self.chain(e.clone(), e.clone(), e)
    }
    fn ln(&self) -> Self {
        let r = self.v.recip();
        self.chain(self.v.ln(), r.clone(), -r.sq())
    }
    fn sqrt(&self) -> Self {
        let s = self.v.sqrt();
        let f1 = s.recip().scale(0.5);
        let f2 = -(f1.clone() / self.v.clone()).scale(0.5);
        self.chain(s, f1, f2)
    }
    fn sin(&self) -> Self {
        let s = self.v.sin();
        self.chain(s.clone(), self.v.cos(), -s)
    }
    fn cos(&self) -> Self {
        let c = self.v.cos();
        self.chain(c.clone(), -self.v.sin(), -c)
    }
    fn atan(&self) -> Self {
        let f1 = self.v.sq().add_f(1.0).recip();
        let f2 = -(self.v.clone() * f1.sq()).scale(2.0);
        self.chain(self.v.atan(), f1, f2)
    }
    fn ln_1p(&self) -> Self {
        let r = self.v.add_f(1.0).recip();
        self.chain(self.v.ln_1p(), r.clone(), -r.sq())
    }
    fn log1p_sq(&self) -> Self {
        let ax = self.v.value().abs();
        let (d1, d2) = if !T::is_enclosure() && ax > 1.0 {
            let inv = self.v.recip();
            let r2 = inv.sq();
            let denom = r2.add_f(1.0);
            let d1 = inv.scale(2.0) / denom.clone();
            let d2 = if ax > 1e150 {
                inv.scale(-2.0) * inv
            } else {
                (r2.clone() - T::cst(1.0)).scale(2.0) * r2 / (denom.clone() * denom)
            };
            (d1, d2)
        } else {
            let z2 = self.v.sq();
            let denom = z2.add_f(1.0);
            let d1 = self.v.scale(2.0) / denom.clone();
            let d2 = (T::cst(1.0) - z2).scale(2.0) / (denom.clone() * denom);
            (d1, d2)
        };
        self.chain(self.v.log1p_sq(), d1, d2)
    }
    fn log1p_sq_div(a: &Self, b: &Self) -> Self {
        let av = a.v.value();
        let bv = b.v.value();
        if av.is_nan() || bv.is_nan() || b.v.lower() <= 0.0 {
            let nan = T::cst(f64::NAN);
            return Self {
                v: nan.clone(),
                d: nan.clone(),
                dd: nan,
            };
        }
        if !T::is_enclosure() && bv == f64::INFINITY {
            return if av.is_finite() {
                Self::constant(T::cst(0.0))
            } else {
                let nan = T::cst(f64::NAN);
                Self {
                    v: nan.clone(),
                    d: nan.clone(),
                    dd: nan,
                }
            };
        }
        if !b.v.upper().is_finite() {
            let nan = T::cst(f64::NAN);
            return Self {
                v: nan.clone(),
                d: nan.clone(),
                dd: nan,
            };
        }
        let f0 = T::log1p_sq_div(&a.v, &b.v);
        let (fa, fb, faa, fab, fbb) = if T::is_enclosure() {
            let a2 = a.v.sq();
            let s = b.v.clone() + a2.clone();
            let inv_s = s.recip();
            let inv_s2 = inv_s.sq();
            let inv_b = b.v.recip();
            let fa = a.v.scale(2.0) * inv_s.clone();
            let fb = -(a2.clone() * inv_b.clone() * inv_s);
            let faa = (b.v.clone() - a2.clone()).scale(2.0) * inv_s2.clone();
            let fab = -(a.v.scale(2.0) * inv_s2.clone());
            let fbb = a2.clone() * (b.v.scale(2.0) + a2) * inv_b.sq() * inv_s2;
            (fa, fb, faa, fab, fbb)
        } else {
            let s = b.v.sqrt();
            let sv = s.value();
            let ax = av.abs();
            let near_boundary = ax >= 0.5 * sv && ax <= 2.0 * sv;
            let faa_near = || {
                let biased = (sv.to_bits() >> 52) & 0x7ff;
                let scale = f64::from_bits(2046_u64.saturating_sub(biased).clamp(513, 1533) << 52);
                let zs = a.v.scale(scale);
                let nus = b.v.scale(scale).scale(scale);
                let diff = T::sub_sq(&nus, &zs);
                let denom = T::add_sq(&nus, &zs);
                (diff.scale(2.0) / denom.sq()).scale(scale).scale(scale)
            };
            if ax > sv {
                let r = s / a.v.clone();
                let r2 = r.sq();
                let q = r2.add_f(1.0);
                let q2 = q.sq();
                let fa = (T::cst(2.0) / q.clone()) / a.v.clone();
                let fb = -(T::cst(1.0) / q) / b.v.clone();
                let faa = if near_boundary {
                    faa_near()
                } else {
                    (((r2.clone() - T::cst(1.0)).scale(2.0) / q2.clone()) / a.v.clone())
                        / a.v.clone()
                };
                let fab = (((T::cst(-2.0) / q2.clone()) / a.v.clone()) / a.v.clone()) / a.v.clone();
                let fbb = (((r2.scale(2.0) + T::cst(1.0)) / q2) / b.v.clone()) / b.v.clone();
                (fa, fb, faa, fab, fbb)
            } else {
                let t = a.v.clone() / s;
                let t2 = t.sq();
                let p = t2.add_f(1.0);
                let p2 = p.sq();
                let w = a.v.clone() / b.v.clone();
                let fa = w.scale(2.0) / p.clone();
                let fb = -(w.clone() / p) * w.clone();
                let faa = if near_boundary {
                    faa_near()
                } else {
                    ((T::cst(1.0) - t2.clone()).scale(2.0) / p2.clone()) / b.v.clone()
                };
                let fab = -(w.scale(2.0) / p2.clone()) / b.v.clone();
                let fbb = ((w.clone() / b.v.clone()) * ((t2 + T::cst(2.0)) / p2)) * w;
                (fa, fb, faa, fab, fbb)
            }
        };
        Self {
            v: f0,
            d: fa.clone() * a.d.clone() + fb.clone() * b.d.clone(),
            dd: fa * a.dd.clone()
                + fb * b.dd.clone()
                + faa * a.d.sq()
                + (fab * a.d.clone() * b.d.clone()).scale(2.0)
                + fbb * b.d.sq(),
        }
    }
    fn exp_m1(&self) -> Self {
        let e = self.v.exp();
        self.chain(self.v.exp_m1(), e.clone(), e)
    }
    fn powi(&self, n: i32) -> Self {
        let nf = f64::from(n);
        let f0 = self.v.powi(n);
        let f1 = self.v.powi(n - 1).scale(nf);
        let f2 = self.v.powi(n - 2).scale(nf * (nf - 1.0));
        self.chain(f0, f1, f2)
    }
    fn softplus(&self) -> Self {
        let s = self.v.sigmoid();
        let sm = (-self.v.clone()).sigmoid();
        self.chain(self.v.softplus(), s.clone(), s * sm)
    }
    fn sigmoid(&self) -> Self {
        let s = self.v.sigmoid();
        let sm = (-self.v.clone()).sigmoid();
        let f1 = s.clone() * sm.clone();
        let f2 = f1.clone() * (sm - s.clone());
        self.chain(s, f1, f2)
    }
    fn erf(&self) -> Self {
        let g = (-self.v.sq())
            .exp()
            .scale(core::f64::consts::FRAC_2_SQRT_PI);
        let f2 = -(g.clone() * self.v.clone()).scale(2.0);
        self.chain(self.v.erf(), g, f2)
    }
    fn erfcx_nonneg(&self) -> Self {
        let f = self.v.erfcx_nonneg();
        let (f1, f2) = if !T::is_enclosure() && self.v.value() >= 15.0 {
            erfcx_asymptotic_derivs(&self.v)
        } else {
            let f1 =
                (self.v.clone() * f.clone()).scale(2.0) - T::cst(core::f64::consts::FRAC_2_SQRT_PI);
            let f2 = f.scale(2.0) + (self.v.clone() * f1.clone()).scale(2.0);
            (f1, f2)
        };
        self.chain(f, f1, f2)
    }
    fn normal_lcdf(&self) -> Self {
        // r = phi(x)/Phi(x) = exp(-x^2/2 - ln sqrt(2pi) - ln Phi(x)); r' = r(-x - r).
        let lp = self.v.normal_lcdf();
        let r = ((-self.v.sq()).scale(0.5) - lp.clone()).exp();
        let r = r.scale((-numenomics_core::special::HALF_LN_2PI).exp());
        let f2 = r.clone() * (-self.v.clone() - r.clone());
        self.chain(lp, r, f2)
    }
    fn lgamma(&self) -> Self {
        self.chain(self.v.lgamma(), self.v.polygamma(0), self.v.polygamma(1))
    }
    fn bessel_ive(&self, n: i32) -> Self {
        if !T::is_enclosure() {
            let (f0, fp, fpp) = special::bessel_ive_int_derivs(n, self.v.value());
            return self.chain(T::cst(f0), T::cst(fp), T::cst(fpp));
        }
        let nu = n.unsigned_abs();
        let f0 = self.v.bessel_ive(n);
        let fm1 = self.v.bessel_ive(nu.abs_diff(1).cast_signed());
        let fp1 = self.v.bessel_ive((nu + 1).cast_signed());
        let fm2 = self.v.bessel_ive(nu.abs_diff(2).cast_signed());
        let fp2 = self.v.bessel_ive((nu + 2).cast_signed());
        // Exact parity-consistent identities for all `x` (including `x < 0` and the `x = 0` cusp):
        //   ive'(n, x)  = 0.5 * (ive(|n-1|, x) + ive(n+1, x)) - s * ive(n, x)
        //   ive''(n, x) = 0.25 * (ive(|n-2|, x) + ive(n+2, x))
        //                 - s * (ive(|n-1|, x) + ive(n+1, x)) + 1.5 * ive(n, x)
        // where `s = +1` on `x > 0`, `s = -1` on `x < 0`, and `s = 0` at `x = 0`.
        let s = bessel_sign_enclosure(&self.v);
        let sum1 = fm1 + fp1;
        let fp = sum1.scale(0.5) - s.clone() * f0.clone();
        let fpp = (fm2 + fp2).scale(0.25) - s * sum1 + f0.scale(1.5);
        self.chain(f0, fp, fpp)
    }
    fn polygamma(&self, n: u32) -> Self {
        self.chain(
            self.v.polygamma(n),
            self.v.polygamma(n + 1),
            self.v.polygamma(n + 2),
        )
    }
    fn logsumexp(xs: &[Self]) -> Self {
        if xs.is_empty() {
            return Self::cst(f64::NEG_INFINITY);
        }
        let vals: Vec<T> = xs.iter().map(|x| x.v.clone()).collect();
        let lse = T::logsumexp(&vals);
        if !lse.value().is_finite() {
            return Self::constant(lse);
        }
        let mut d = T::cst(0.0);
        let mut second = T::cst(0.0);
        for x in xs {
            let p = (x.v.clone() - lse.clone()).exp();
            d = d + p.clone() * x.d.clone();
            second = second + p * (x.dd.clone() + x.d.sq());
        }
        let dd = second - d.sq();
        Self { v: lse, d, dd }
    }
    fn wiener_log_g(u: &Self, w: &Self) -> IrResult<Self> {
        let [g, gu, gw, guu, guw, gww] = T::wiener_log_g_derivs(&u.v, &w.v)?;
        let d = gu.clone() * u.d.clone() + gw.clone() * w.d.clone();
        let dd = guu * u.d.sq()
            + (guw * u.d.clone() * w.d.clone()).scale(2.0)
            + gww * w.d.sq()
            + gu * u.dd.clone()
            + gw * w.dd.clone();
        Ok(Self { v: g, d, dd })
    }
    fn opaque_eval(leaf: &dyn OpaqueDensity, label: &str, args: &[Self]) -> IrResult<Self> {
        jet_opaque(leaf, label, args)
    }
    fn select_cmp(cmp: BranchCmp, lhs: &Self, rhs: &Self, then_v: &Self, else_v: &Self) -> Self {
        if !T::is_enclosure() {
            let (av, bv) = (lhs.value(), rhs.value());
            return if av.is_nan() || bv.is_nan() {
                Self::cst(f64::NAN)
            } else if CmpOp::from(cmp).eval(av, bv) {
                then_v.clone()
            } else {
                else_v.clone()
            };
        }
        Self {
            v: T::select_cmp(cmp, &lhs.v, &rhs.v, &then_v.v, &else_v.v),
            d: T::select_cmp(cmp, &lhs.v, &rhs.v, &then_v.d, &else_v.d),
            dd: T::select_cmp(cmp, &lhs.v, &rhs.v, &then_v.dd, &else_v.dd),
        }
    }
}

/// Dispatch helper so `Jet2<f64>` can call the leaf's gradient / HVP while other jet bases
/// report the missing extension honestly.
fn jet_opaque<T: Real>(
    leaf: &dyn OpaqueDensity,
    label: &str,
    args: &[Jet2<T>],
) -> IrResult<Jet2<T>> {
    // f64 callbacks are not rigorous enclosures: refuse them for interval-valued jets.
    if T::is_enclosure() {
        return Err(opaque_missing(
            label,
            "taylor_jet",
            "interval-valued jet extension",
        ));
    }
    let x: Vec<f64> = args.iter().map(|a| a.v.value()).collect();
    let dir: Vec<f64> = args.iter().map(|a| a.d.value()).collect();
    let curv: Vec<f64> = args.iter().map(|a| a.dd.value()).collect();
    let mut grad = vec![0.0; x.len()];
    let f = leaf
        .gradient(&x, &mut grad)
        .ok_or_else(|| opaque_missing(label, "gradient", "gradient"))?;
    let d: f64 = grad.iter().zip(&dir).map(|(g, v)| g * v).sum();
    let g_curv: f64 = grad.iter().zip(&curv).map(|(g, c)| g * c).sum();
    let needs_hvp = dir.iter().any(|&v| v != 0.0);
    let quad = if needs_hvp {
        let mut hv = vec![0.0; x.len()];
        leaf.hvp(&x, &dir, &mut hv)
            .ok_or_else(|| opaque_missing(label, "taylor_jet", "Hessian-vector product"))?;
        hv.iter().zip(&dir).map(|(h, v)| h * v).sum()
    } else {
        0.0
    };
    Ok(Jet2 {
        v: T::cst(f),
        d: T::cst(d),
        dd: T::cst(quad + g_curv),
    })
}

/// First-order forward-mode dual number `x(t) = v + d t + O(t^2)`.
///
/// The gradient fast path of [`crate::graph::FactorGraph`] (no second-order terms). The
/// primal arithmetic mirrors the base scalar operation for operation (including a true
/// division), so `Dual<f64>` primals are bit-identical to `f64` evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dual<T> {
    /// Primal value.
    pub v: T,
    /// Directional derivative.
    pub d: T,
}

impl<T: Real> Dual<T> {
    /// Constant dual (zero tangent).
    #[must_use]
    pub fn constant(v: T) -> Self {
        Self { v, d: T::cst(0.0) }
    }

    /// Seeded variable `x + t * dir`.
    #[must_use]
    pub fn seed(v: T, dir: T) -> Self {
        Self { v, d: dir }
    }

    /// Apply a scalar function with value `f0` and first derivative `f1`.
    #[must_use]
    pub fn chain(&self, f0: T, f1: T) -> Self {
        Self {
            v: f0,
            d: f1 * self.d.clone(),
        }
    }
}

impl<T: Real> Add for Dual<T> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            d: self.d + rhs.d,
        }
    }
}

impl<T: Real> Sub for Dual<T> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            d: self.d - rhs.d,
        }
    }
}

impl<T: Real> Mul for Dual<T> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let d = self.d * rhs.v.clone() + self.v.clone() * rhs.d;
        Self {
            v: self.v * rhs.v,
            d,
        }
    }
}

impl<T: Real> Div for Dual<T> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        // (x / y)' = (x' - (x / y) y') / y.
        let v = self.v / rhs.v.clone();
        let d = (self.d - v.clone() * rhs.d) / rhs.v;
        Self { v, d }
    }
}

impl<T: Real> Neg for Dual<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: -self.d,
        }
    }
}

impl<T: Real> Real for Dual<T> {
    fn cst(x: f64) -> Self {
        Self::constant(T::cst(x))
    }
    fn value(&self) -> f64 {
        self.v.value()
    }
    fn lower(&self) -> f64 {
        self.v.lower()
    }
    fn upper(&self) -> f64 {
        self.v.upper()
    }
    fn is_enclosure() -> bool {
        T::is_enclosure()
    }
    fn abs_val(&self) -> Self {
        let s = self.v.value();
        let d = if s > 0.0 {
            self.d.clone()
        } else if s < 0.0 {
            -self.d.clone()
        } else {
            T::cst(0.0)
        };
        Self {
            v: self.v.abs_val(),
            d,
        }
    }
    fn exp(&self) -> Self {
        let e = self.v.exp();
        self.chain(e.clone(), e)
    }
    fn ln(&self) -> Self {
        self.chain(self.v.ln(), self.v.recip())
    }
    fn sqrt(&self) -> Self {
        let s = self.v.sqrt();
        let f1 = s.recip().scale(0.5);
        self.chain(s, f1)
    }
    fn sin(&self) -> Self {
        self.chain(self.v.sin(), self.v.cos())
    }
    fn cos(&self) -> Self {
        self.chain(self.v.cos(), -self.v.sin())
    }
    fn atan(&self) -> Self {
        self.chain(self.v.atan(), self.v.sq().add_f(1.0).recip())
    }
    fn ln_1p(&self) -> Self {
        self.chain(self.v.ln_1p(), self.v.add_f(1.0).recip())
    }
    fn log1p_sq(&self) -> Self {
        let d1 = if !T::is_enclosure() && self.v.value().abs() > 1.0 {
            let inv = self.v.recip();
            let r2 = inv.sq();
            inv.scale(2.0) / r2.add_f(1.0)
        } else {
            self.v.scale(2.0) / self.v.sq().add_f(1.0)
        };
        self.chain(self.v.log1p_sq(), d1)
    }
    fn log1p_sq_div(a: &Self, b: &Self) -> Self {
        let av = a.v.value();
        let bv = b.v.value();
        if av.is_nan() || bv.is_nan() || b.v.lower() <= 0.0 {
            let nan = T::cst(f64::NAN);
            return Self {
                v: nan.clone(),
                d: nan,
            };
        }
        if !T::is_enclosure() && bv == f64::INFINITY {
            return if av.is_finite() {
                Self::constant(T::cst(0.0))
            } else {
                let nan = T::cst(f64::NAN);
                Self {
                    v: nan.clone(),
                    d: nan,
                }
            };
        }
        if !b.v.upper().is_finite() {
            let nan = T::cst(f64::NAN);
            return Self {
                v: nan.clone(),
                d: nan,
            };
        }
        let f0 = T::log1p_sq_div(&a.v, &b.v);
        let (fa, fb) = if T::is_enclosure() {
            let a2 = a.v.sq();
            let inv_s = (b.v.clone() + a2.clone()).recip();
            (a.v.scale(2.0) * inv_s.clone(), -(a2 / b.v.clone()) * inv_s)
        } else {
            let s = b.v.sqrt();
            if av.abs() > s.value() {
                let r = s / a.v.clone();
                let q = r.sq().add_f(1.0);
                (
                    (T::cst(2.0) / q.clone()) / a.v.clone(),
                    -(T::cst(1.0) / q) / b.v.clone(),
                )
            } else {
                let t = a.v.clone() / s;
                let p = t.sq().add_f(1.0);
                let w = a.v.clone() / b.v.clone();
                (w.scale(2.0) / p.clone(), -(w.clone() / p) * w)
            }
        };
        Self {
            v: f0,
            d: fa * a.d.clone() + fb * b.d.clone(),
        }
    }
    fn exp_m1(&self) -> Self {
        self.chain(self.v.exp_m1(), self.v.exp())
    }
    fn powi(&self, n: i32) -> Self {
        let f1 = self.v.powi(n - 1).scale(f64::from(n));
        self.chain(self.v.powi(n), f1)
    }
    fn softplus(&self) -> Self {
        self.chain(self.v.softplus(), self.v.sigmoid())
    }
    fn sigmoid(&self) -> Self {
        let s = self.v.sigmoid();
        let sm = (-self.v.clone()).sigmoid();
        self.chain(s.clone(), s * sm)
    }
    fn erf(&self) -> Self {
        let g = (-self.v.sq())
            .exp()
            .scale(core::f64::consts::FRAC_2_SQRT_PI);
        self.chain(self.v.erf(), g)
    }
    fn erfcx_nonneg(&self) -> Self {
        let f = self.v.erfcx_nonneg();
        let f1 = if !T::is_enclosure() && self.v.value() >= 15.0 {
            erfcx_asymptotic_derivs(&self.v).0
        } else {
            (self.v.clone() * f.clone()).scale(2.0) - T::cst(core::f64::consts::FRAC_2_SQRT_PI)
        };
        self.chain(f, f1)
    }
    fn normal_lcdf(&self) -> Self {
        // Derivative phi(x)/Phi(x), computed in log space on the primal.
        let lp = self.v.normal_lcdf();
        let r = ((-self.v.sq()).scale(0.5) - lp.clone()).exp();
        let r = r.scale((-numenomics_core::special::HALF_LN_2PI).exp());
        self.chain(lp, r)
    }
    fn lgamma(&self) -> Self {
        self.chain(self.v.lgamma(), self.v.polygamma(0))
    }
    fn bessel_ive(&self, n: i32) -> Self {
        if !T::is_enclosure() {
            let (f0, fp, _) = special::bessel_ive_int_derivs(n, self.v.value());
            return self.chain(T::cst(f0), T::cst(fp));
        }
        let nu = n.unsigned_abs();
        let f0 = self.v.bessel_ive(n);
        let fm1 = self.v.bessel_ive(nu.abs_diff(1).cast_signed());
        let fp1 = self.v.bessel_ive((nu + 1).cast_signed());
        let s = bessel_sign_enclosure(&self.v);
        let fp = (fm1 + fp1).scale(0.5) - s * f0.clone();
        self.chain(f0, fp)
    }
    fn polygamma(&self, n: u32) -> Self {
        self.chain(self.v.polygamma(n), self.v.polygamma(n + 1))
    }
    fn logsumexp(xs: &[Self]) -> Self {
        if xs.is_empty() {
            return Self::cst(f64::NEG_INFINITY);
        }
        let vals: Vec<T> = xs.iter().map(|x| x.v.clone()).collect();
        let lse = T::logsumexp(&vals);
        if !lse.value().is_finite() {
            return Self::constant(lse);
        }
        let mut d = T::cst(0.0);
        for x in xs {
            d = d + (x.v.clone() - lse.clone()).exp() * x.d.clone();
        }
        Self { v: lse, d }
    }
    fn wiener_log_g(u: &Self, w: &Self) -> IrResult<Self> {
        let [g, gu, gw, ..] = T::wiener_log_g_derivs(&u.v, &w.v)?;
        Ok(Self {
            v: g,
            d: gu * u.d.clone() + gw * w.d.clone(),
        })
    }
    fn opaque_eval(leaf: &dyn OpaqueDensity, label: &str, args: &[Self]) -> IrResult<Self> {
        // f64 callbacks are not rigorous enclosures: refuse them for interval-valued duals.
        if T::is_enclosure() {
            return Err(opaque_missing(
                label,
                "gradient",
                "interval-valued gradient extension",
            ));
        }
        let x: Vec<f64> = args.iter().map(|a| a.v.value()).collect();
        let mut grad = vec![0.0; x.len()];
        let f = leaf
            .gradient(&x, &mut grad)
            .ok_or_else(|| opaque_missing(label, "gradient", "gradient"))?;
        let d: f64 = grad.iter().zip(args).map(|(g, a)| g * a.d.value()).sum();
        Ok(Self {
            v: T::cst(f),
            d: T::cst(d),
        })
    }
    fn select_cmp(cmp: BranchCmp, lhs: &Self, rhs: &Self, then_v: &Self, else_v: &Self) -> Self {
        if !T::is_enclosure() {
            let (av, bv) = (lhs.value(), rhs.value());
            return if av.is_nan() || bv.is_nan() {
                Self::cst(f64::NAN)
            } else if CmpOp::from(cmp).eval(av, bv) {
                then_v.clone()
            } else {
                else_v.clone()
            };
        }
        Self {
            v: T::select_cmp(cmp, &lhs.v, &rhs.v, &then_v.v, &else_v.v),
            d: T::select_cmp(cmp, &lhs.v, &rhs.v, &then_v.d, &else_v.d),
        }
    }
}

/// Convert an `f64` slice to constants of scalar type `T`.
#[must_use]
pub fn lift_slice<T: Real>(xs: &[f64]) -> Vec<T> {
    xs.iter().map(|&x| T::cst(x)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fd<F: Fn(f64) -> f64>(f: F, x: f64) -> (f64, f64) {
        let h = 1e-4;
        let d = (f(x + h) - f(x - h)) / (2.0 * h);
        let dd = (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h);
        (d, dd)
    }

    #[test]
    fn jet_chain_rules_match_finite_differences() {
        let x0 = 0.731;
        type J = Jet2<f64>;
        let cases: Vec<(Box<dyn Fn(J) -> J>, Box<dyn Fn(f64) -> f64>)> = vec![
            (
                Box::new(|x: J| x.exp() * x.sin()),
                Box::new(|x: f64| x.exp() * x.sin()),
            ),
            (
                Box::new(|x: J| x.ln() / x.sqrt()),
                Box::new(|x: f64| x.ln() / x.sqrt()),
            ),
            (
                Box::new(|x: J| x.softplus() + x.sigmoid()),
                Box::new(|x: f64| special::softplus(x) + special::sigmoid(x)),
            ),
            (
                Box::new(|x: J| x.erf() * x.powi(3)),
                Box::new(|x: f64| special::erf(x) * x.powi(3)),
            ),
            (
                Box::new(|x: J| x.lgamma() + x.polygamma(0)),
                Box::new(|x: f64| special::lgamma(x) + special::digamma(x)),
            ),
            (
                Box::new(|x: J| x.ln_1p() - x.exp_m1() + x.cos()),
                Box::new(|x: f64| x.ln_1p() - x.exp_m1() + x.cos()),
            ),
        ];
        for (jf, ff) in cases {
            let j = jf(Jet2::seed(x0, 1.0));
            let (d, dd) = fd(&ff, x0);
            assert!((j.v - ff(x0)).abs() < 1e-14);
            assert!((j.d - d).abs() < 1e-7, "{} vs {d}", j.d);
            assert!((j.dd - dd).abs() < 1e-5, "{} vs {dd}", j.dd);
        }
    }

    #[test]
    fn dual_matches_jet_first_order_and_f64_primal_bitwise() {
        type D = Dual<f64>;
        type J = Jet2<f64>;
        let x0 = 0.731;
        let cases: Vec<(
            Box<dyn Fn(D) -> D>,
            Box<dyn Fn(J) -> J>,
            Box<dyn Fn(f64) -> f64>,
        )> = vec![
            (
                Box::new(|x: D| x.exp() * x.sin() / x.cos().add_f(2.0)),
                Box::new(|x: J| x.exp() * x.sin() / x.cos().add_f(2.0)),
                Box::new(|x: f64| x.exp() * x.sin() / (x.cos() + 2.0)),
            ),
            (
                Box::new(|x: D| x.ln() / x.sqrt() + x.powi(3)),
                Box::new(|x: J| x.ln() / x.sqrt() + x.powi(3)),
                Box::new(|x: f64| x.ln() / x.sqrt() + x.powi(3)),
            ),
            (
                Box::new(|x: D| x.softplus() - x.sigmoid() + x.log_sigmoid()),
                Box::new(|x: J| x.softplus() - x.sigmoid() + x.log_sigmoid()),
                Box::new(|x: f64| {
                    special::softplus(x) - special::sigmoid(x) - special::softplus(-x)
                }),
            ),
            (
                Box::new(|x: D| x.erf() * x.lgamma() + x.polygamma(1)),
                Box::new(|x: J| x.erf() * x.lgamma() + x.polygamma(1)),
                Box::new(|x: f64| special::erf(x) * special::lgamma(x) + special::polygamma(1, x)),
            ),
            (
                Box::new(|x: D| x.ln_1p() - x.exp_m1() + D::logsumexp(&[x, x.scale(2.0)])),
                Box::new(|x: J| x.ln_1p() - x.exp_m1() + J::logsumexp(&[x, x.scale(2.0)])),
                Box::new(|x: f64| x.ln_1p() - x.exp_m1() + special::log_sum_exp(&[x, 2.0 * x])),
            ),
        ];
        for (df, jf, ff) in cases {
            let d = df(Dual::seed(x0, 1.0));
            let j = jf(Jet2::seed(x0, 1.0));
            assert_eq!(
                d.v.to_bits(),
                ff(x0).to_bits(),
                "primal is the f64 evaluation"
            );
            assert!(
                (d.d - j.d).abs() <= 1e-14 * j.d.abs().max(1.0),
                "{} vs {}",
                d.d,
                j.d
            );
        }
        // Wiener series: first-order tuple of the bivariate derivatives.
        let (u, w) = (Dual::seed(0.4, 1.0), Dual::seed(0.3, -0.5));
        let g = D::wiener_log_g(&u, &w).unwrap();
        let [g0, gu, gw, ..] = f64::wiener_log_g_derivs(&0.4, &0.3).unwrap();
        assert_eq!(g.v.to_bits(), g0.to_bits());
        assert_eq!(
            g.v.to_bits(),
            f64::wiener_log_g(&0.4, &0.3).unwrap().to_bits()
        );
        assert!((g.d - (gu - 0.5 * gw)).abs() < 1e-14);
    }

    #[test]
    fn normal_log_cdf_and_log_diff_exp_dual_jet_interval() {
        type D = Dual<f64>;
        type J = Jet2<f64>;
        // Extreme tails stay finite and match finite differences through Dual/Jet2 chains.
        for x0 in [-20.0f64, -3.0, -0.4, 0.9, 20.0] {
            let d = D::seed(x0, 1.0).normal_lcdf();
            let j = J::seed(x0, 1.0).normal_lcdf();
            assert_eq!(d.v.to_bits(), special::normal_lcdf(x0).to_bits(), "{x0}");
            assert_eq!(j.v.to_bits(), d.v.to_bits(), "{x0}");
            // Central finite difference of the (stable) f64 kernel.
            let h = 1e-5 * x0.abs().max(1.0);
            let fd = (special::normal_lcdf(x0 + h) - special::normal_lcdf(x0 - h)) / (2.0 * h);
            assert!(
                (d.d - fd).abs() < 1e-6 * fd.abs().max(1.0),
                "x={x0}: {} vs {fd}",
                d.d
            );
            let fd2 = (special::normal_lcdf(x0 + h) - 2.0 * special::normal_lcdf(x0)
                + special::normal_lcdf(x0 - h))
                / (h * h);
            assert!(
                (j.dd - fd2).abs() < 1e-4 * fd2.abs().max(1.0),
                "x={x0}: jet dd {} vs fd {fd2}",
                j.dd
            );
            // lccdf is exactly lcdf at -x in every semantics.
            assert_eq!(
                D::seed(x0, 1.0).normal_lccdf().v.to_bits(),
                special::normal_lccdf(x0).to_bits()
            );
        }
        // log_diff_exp through Dual: partial derivatives 1 + e^{b-L} and -e^{b-L}.
        for (a0, b0) in [(0.3f64, -1.2), (-20.0, -21.0), (2.0, 1.999_999)] {
            let l = special::log_diff_exp(a0, b0);
            let e = (b0 - l).exp();
            let da = D::log_diff_exp(&D::seed(a0, 1.0), &D::constant(b0));
            let db = D::log_diff_exp(&D::constant(a0), &D::seed(b0, 1.0));
            assert_eq!(da.v.to_bits(), l.to_bits(), "({a0},{b0})");
            assert!(
                (da.d - (1.0 + e)).abs() < 1e-12 * (1.0 + e).max(1.0),
                "({a0},{b0}): {} vs {}",
                da.d,
                1.0 + e
            );
            assert!(
                (db.d + e).abs() < 1e-12 * e.max(1.0),
                "({a0},{b0}): {} vs {}",
                db.d,
                -e
            );
            // Jet2 second derivative along a is analytic: d/da (1 + e^{b-L}) = -e^{b-L}(1+e^{b-L}).
            let j = J::log_diff_exp(&J::seed(a0, 1.0), &J::constant(b0));
            let dd_exact = -e * (1.0 + e);
            assert!(
                (j.dd - dd_exact).abs() < 1e-11 * dd_exact.abs().max(1.0),
                "({a0},{b0}): {} vs analytic {dd_exact}",
                j.dd
            );
            if a0 - b0 < 0.1 {
                continue;
            }
            let h = 1e-5;
            let fp = special::log_diff_exp(a0 + h, b0);
            let fm = special::log_diff_exp(a0 - h, b0);
            let f0 = special::log_diff_exp(a0, b0);
            let fd_d = (fp - fm) / (2.0 * h);
            let fd_dd = (fp - 2.0 * f0 + fm) / (h * h);
            assert!(
                (j.d - fd_d).abs() < 1e-6 * fd_d.abs().max(1.0),
                "({a0},{b0})"
            );
            assert!(
                (j.dd - fd_dd).abs() < 1e-4 * fd_dd.abs().max(1.0),
                "({a0},{b0}): {} vs {fd_dd}",
                j.dd
            );
        }
        // Interval enclosures contain the point values and stay finite in the tails.
        for x0 in [-20.0f64, -1.0, 0.5, 20.0] {
            let iv = crate::interval::Interval::new(x0 - 0.05, x0 + 0.05).unwrap();
            let enc = iv.normal_lcdf();
            assert!(
                enc.lower() <= special::normal_lcdf(x0) && special::normal_lcdf(x0) <= enc.upper(),
                "{x0}"
            );
            assert!(enc.lower().is_finite() && enc.upper().is_finite(), "{x0}");
            let enc_c = iv.normal_lccdf();
            assert!(
                enc_c.lower() <= special::normal_lccdf(x0)
                    && special::normal_lccdf(x0) <= enc_c.upper(),
                "{x0}"
            );
        }
        let enc = crate::scalar::Real::log_diff_exp(
            &crate::interval::Interval::new(-20.0, -19.9).unwrap(),
            &crate::interval::Interval::new(-21.05, -20.95).unwrap(),
        );
        let pt = special::log_diff_exp(-19.95, -21.0);
        assert!(enc.lower() <= pt && pt <= enc.upper(), "{enc:?} vs {pt}");
    }

    #[test]
    fn jet_logsumexp_derivatives() {
        let f = |x: f64| special::log_sum_exp(&[x, 2.0 * x, -x + 1.0]);
        let x = Jet2::seed(0.3, 1.0);
        let j = Jet2::logsumexp(&[x, x.scale(2.0), (-x).add_f(1.0)]);
        let (d, dd) = fd(f, 0.3);
        assert!((j.d - d).abs() < 1e-8);
        assert!((j.dd - dd).abs() < 1e-5);
    }

    #[test]
    fn bessel_ive_dual_and_jet2_interval_enclosure_soundness() {
        use crate::interval::Interval;

        // P2(d) regression: negative, endpoint-zero, zero-crossing, and unbounded intervals
        // must soundly enclose (f, f', f'') at every interior and endpoint sample.
        let intervals = [
            Interval::new(0.5, 3.0).unwrap(),
            Interval::new(-3.0, -0.5).unwrap(),
            Interval::new(0.0, 2.0).unwrap(),
            Interval::new(-2.0, 0.0).unwrap(),
            Interval::new(-2.0, 2.0).unwrap(),
            Interval::new(0.0, 0.0).unwrap(),
            Interval {
                lo: 0.0,
                hi: f64::INFINITY,
            },
        ];
        for n in [0_i32, 1, 2, 5, -1] {
            for iv in intervals {
                let d_enc = Dual::seed(iv, Interval::point(1.0)).bessel_ive(n);
                let j_enc = Jet2::seed(iv, Interval::point(1.0)).bessel_ive(n);
                let lo = iv.lo.max(-10.0);
                let hi = iv.hi.min(10.0);
                for k in 0..=40 {
                    let x = if hi <= lo {
                        lo
                    } else {
                        lo + (hi - lo) * (f64::from(k) / 40.0)
                    };
                    let (f0, fp, fpp) = special::bessel_ive_int_derivs(n, x);
                    assert!(
                        d_enc.v.contains(f0) && d_enc.d.contains(fp),
                        "Dual n={n}, iv={iv:?}, x={x}: ({f0:e}, {fp:e}) not in ({:?}, {:?})",
                        d_enc.v,
                        d_enc.d
                    );
                    assert!(
                        j_enc.v.contains(f0) && j_enc.d.contains(fp) && j_enc.dd.contains(fpp),
                        "Jet2 n={n}, iv={iv:?}, x={x}: ({f0:e}, {fp:e}, {fpp:e}) not in ({:?}, {:?}, {:?})",
                        j_enc.v,
                        j_enc.d,
                        j_enc.dd
                    );
                }
            }
        }
    }
}
