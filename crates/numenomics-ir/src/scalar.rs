//! The generic [`Real`] scalar abstraction behind the four evaluation semantics.
//!
//! Every factor log-density in [`crate::graph`] is written **once**, generically over
//! [`Real`], and instantiated with:
//!
//! | Scalar              | Semantics                                                  |
//! |---------------------|------------------------------------------------------------|
//! | `f64`               | `eval_log_density`                                         |
//! | [`Dual<f64>`]       | `eval_log_density_grad` / `eval_subset_grad_coords` (exact first-order forward mode; Gaussian marginals use an analytic reverse-mode adjoint) |
//! | [`Jet2<f64>`]       | `eval_taylor_jet` (exact forward-mode `f, f', f''` along one direction) |
//! | [`Interval`]        | `eval_interval_enclosure` (outward-rounded)                |
//! | [`Jet2<Interval>`]  | 1D ray Taylor models ([`crate::interval::RayTaylor1`])     |
//!
//! Branches inside generic code must only depend on [`Real::value`] (never on the scalar
//! itself), so that all four instantiations follow the same code path.

use core::fmt::Debug;
use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::error::{IrError, IrResult};
use crate::graph::OpaqueDensity;
use crate::special;
use crate::wiener;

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
    /// `ln(1 + x)`.
    #[must_use]
    fn ln_1p(&self) -> Self;
    /// `e^x - 1`.
    #[must_use]
    fn exp_m1(&self) -> Self;
    /// Integer power.
    #[must_use]
    fn powi(&self, n: i32) -> Self;
    /// Stable `ln(1 + e^x)`.
    #[must_use]
    fn softplus(&self) -> Self;
    /// Logistic sigmoid.
    #[must_use]
    fn sigmoid(&self) -> Self;
    /// Error function.
    #[must_use]
    fn erf(&self) -> Self;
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
    fn ln_1p(&self) -> Self {
        f64::ln_1p(*self)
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
    fn lgamma(&self) -> Self {
        special::lgamma(*self)
    }
    #[inline]
    fn polygamma(&self, n: u32) -> Self {
        special::polygamma(n, *self)
    }
    fn logsumexp(xs: &[Self]) -> Self {
        special::logsumexp(xs)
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
    fn ln_1p(&self) -> Self {
        let r = self.v.add_f(1.0).recip();
        self.chain(self.v.ln_1p(), r.clone(), -r.sq())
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
    fn lgamma(&self) -> Self {
        self.chain(self.v.lgamma(), self.v.polygamma(0), self.v.polygamma(1))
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
    fn ln_1p(&self) -> Self {
        self.chain(self.v.ln_1p(), self.v.add_f(1.0).recip())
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
    fn lgamma(&self) -> Self {
        self.chain(self.v.lgamma(), self.v.polygamma(0))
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
                Box::new(|x: f64| x.ln_1p() - x.exp_m1() + special::logsumexp(&[x, 2.0 * x])),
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
    fn jet_logsumexp_derivatives() {
        let f = |x: f64| special::logsumexp(&[x, 2.0 * x, -x + 1.0]);
        let x = Jet2::seed(0.3, 1.0);
        let j = Jet2::logsumexp(&[x, x.scale(2.0), (-x).add_f(1.0)]);
        let (d, dd) = fd(f, 0.3);
        assert!((j.d - d).abs() < 1e-8);
        assert!((j.dd - dd).abs() < 1e-5);
    }
}
