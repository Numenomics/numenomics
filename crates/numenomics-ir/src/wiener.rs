//! Exact Wiener first-passage-time density and Girsanov drift collapse (Astra A1).
//!
//! # Conventions
//!
//! Parameters follow Stan's 4-parameter `wiener_lpdf(rt | a, ndt, w, v)`: boundary separation
//! `a > 0`, non-decision time `ndt`, relative starting point `w in (0, 1)`, drift `v`; the
//! density is that of hitting the **upper** boundary at decision time `t = rt - ndt`.
//! Lower-boundary responses use the mirrored process `f_lower(t | v, a, w) = f_upper(t | -v, a, 1 - w)`.
//!
//! Writing `g(u | w)` for the normalized (unit separation, zero drift) lower-boundary
//! density at normalized time `u = t / a^2`:
//!
//! ```text
//! ln f_upper(t | v, a, w) = -2 ln a + v a (1 - w) - v^2 t / 2 + ln g(t / a^2 | 1 - w)
//! ```
//!
//! # Girsanov structure
//!
//! The drift enters only through `v B - v^2 T / 2` (exponential tilt, Girsanov), so for a
//! person with trials `j` the likelihood is `exp(C + v B - v^2 T / 2)` where the
//! drift-independent series constant `C` is computed **once per `(a, ndt)`**. An additive
//! Gaussian drift `v = alpha_1 + u_1`, `u_1 ~ N(0, tau_1^2)` (plus an optional Gaussian
//! regression link on `u_1`) therefore integrates out in closed form.

use core::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::{IrError, IrResult};
use crate::quadrature;
use crate::scalar::{BivariateDerivs, Real};
use numenomics_core::special::{self, HALF_LN_2PI};

/// Which absorbing boundary a response hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Boundary {
    /// Upper boundary (Stan's `wiener_lpdf` convention).
    Upper,
    /// Lower boundary (mirrored process).
    Lower,
}

/// Relative truncation target for enclosure series (far below one ULP of the sum); the
/// rigorous tail bound is added on top.
const SERIES_REL_TOL: f64 = 1e-20;

/// Relative truncation target for point scalars (`f64`, `Dual<f64>`, `Jet2<f64>`): stop
/// once the next-term bound (which also dominates every derivative series) drops below
/// one machine epsilon of the sum. The remainder is super-geometric, so the truncation
/// error is at the rounding level of the sum itself.
const POINT_REL_TOL: f64 = f64::EPSILON;

/// `(tolerance, minimum index)` of the series stopping rule: enclosures keep the
/// conservative rule their tail enclosure was proven for, and derivative calls keep
/// `min_k = 2` so `large_time` always includes the leading non-zero `u`-derivative term
/// (`k = 2`, since `k = 1` has `-(k^2 - 1) = 0`).
fn stopping_rule<T: Real>(derivs: bool) -> (f64, f64) {
    if T::is_enclosure() {
        (SERIES_REL_TOL, 2.0)
    } else if derivs {
        (POINT_REL_TOL, 2.0)
    } else {
        (POINT_REL_TOL, 1.0)
    }
}
/// Hard cap on series terms (never reached for valid inputs).
const MAX_TERMS: usize = 100_000;

/// `-(k^2 - 1) pi^2 / 2`-type exponent constant.
const PI2_HALF: f64 = PI * PI / 2.0;

fn invalid(msg: &str) -> IrError {
    IrError::SemanticsUnavailable {
        semantics: "interval",
        factor: "wiener".into(),
        reason: msg.into(),
    }
}

/// Series for `ln g(u | w)` and (optionally) its derivatives
/// `[g, g_u, g_w, g_uu, g_uw, g_ww]` (unused entries are zero when `derivs = false`).
///
/// Generic over the base scalar: point scalars stop once the next-term bound (covering the
/// derivative series too) is below `f64::EPSILON` of the sum, with no tail bookkeeping;
/// interval scalars truncate at relative `1e-20` and add a rigorous 60-term tail enclosure
/// valid uniformly over the input box.
///
/// # Errors
/// For enclosure scalars, returns an error when the input box touches `u <= 0` or leaves
/// `w in (0, 1)`. Point scalars return `-inf` (outside support) or `NaN` (invalid `w`).
pub fn log_g_series<T: Real>(u: &T, w: &T, derivs: bool) -> IrResult<BivariateDerivs<T>> {
    let zero = || T::cst(0.0);
    let (u_lo, u_hi, w_lo, w_hi) = (u.lower(), u.upper(), w.lower(), w.upper());
    if !(w_lo > 0.0 && w_hi < 1.0) {
        if T::is_enclosure() {
            return Err(invalid("starting point box leaves (0, 1)"));
        }
        let nan = T::cst(f64::NAN);
        return Ok([
            nan.clone(),
            nan.clone(),
            nan.clone(),
            nan.clone(),
            nan.clone(),
            nan,
        ]);
    }
    if !(u_lo > 0.0) {
        if T::is_enclosure() {
            return Err(invalid("decision-time box touches the wall u <= 0"));
        }
        let ninf = T::cst(f64::NEG_INFINITY);
        return Ok([ninf, zero(), zero(), zero(), zero(), zero()]);
    }
    let (um, wm) = (u.value(), w.value());
    let r_small = ((2.0 - wm) / wm) * (-2.0 * (1.0 - wm) / um).exp();
    let r_large = 4.0 * (-3.0 * PI2_HALF * um).exp();
    if r_small <= r_large {
        Ok(small_time(u, w, derivs, u_lo, u_hi))
    } else {
        Ok(large_time(u, w, derivs, u_lo))
    }
}

/// Accumulator of a series and its derivative series.
struct Sums<T> {
    s: T,
    su: T,
    sw: T,
    suu: T,
    suw: T,
    sww: T,
}

impl<T: Real> Sums<T> {
    fn new() -> Self {
        Self {
            s: T::cst(0.0),
            su: T::cst(0.0),
            sw: T::cst(0.0),
            suu: T::cst(0.0),
            suw: T::cst(0.0),
            sww: T::cst(0.0),
        }
    }

    fn widen(self, tail: f64) -> Self {
        if !T::is_enclosure() {
            return self;
        }
        Self {
            s: self.s.widen_abs(tail),
            su: self.su.widen_abs(tail),
            sw: self.sw.widen_abs(tail),
            suu: self.suu.widen_abs(tail),
            suw: self.suw.widen_abs(tail),
            sww: self.sww.widen_abs(tail),
        }
    }

    /// Combine with base-term derivatives `[b, b_u, b_w, b_uu, b_uw, b_ww]` into `ln g` derivatives.
    fn finish(self, base: [T; 6], derivs: bool) -> BivariateDerivs<T> {
        let [b, bu, bw, buu, buw, bww] = base;
        let g = b + self.s.ln();
        if !derivs {
            return [
                g,
                T::cst(0.0),
                T::cst(0.0),
                T::cst(0.0),
                T::cst(0.0),
                T::cst(0.0),
            ];
        }
        let ru = self.su / self.s.clone();
        let rw = self.sw / self.s.clone();
        let gu = bu + ru.clone();
        let gw = bw + rw.clone();
        let guu = buu + self.suu / self.s.clone() - ru.sq();
        let gww = bww + self.sww / self.s.clone() - rw.sq();
        let guw = buw + self.suw / self.s - ru * rw;
        [g, gu, gw, guu, guw, gww]
    }
}

/// Small-time representation
/// `ln g = -ln sqrt(2 pi) - 1.5 ln u - w^2 / (2u) + ln sum_k (w + 2k) exp(-2k(k + w)/u)`.
fn small_time<T: Real>(u: &T, w: &T, derivs: bool, u_lo: f64, u_hi: f64) -> BivariateDerivs<T> {
    let c = T::cst;
    let mut acc = Sums::<T>::new();
    let inv_u = u.recip();
    let inv_u2 = inv_u.sq();
    let add_term = |k: f64, acc: &mut Sums<T>| {
        // e_k = exp(-2k(k+w)/u), term = (w + 2k) e_k.
        let kw = w.add_f(k);
        let expo = (kw.clone() * inv_u.clone()).scale(-2.0 * k);
        let e = expo.exp();
        let x = w.add_f(2.0 * k);
        let term = x.clone() * e.clone();
        acc.s = acc.s.clone() + term.clone();
        if derivs {
            let q = (kw * inv_u2.clone()).scale(2.0 * k); // 2k(k+w)/u^2
            let p = (x.clone() * inv_u.clone()).scale(2.0 * k); // (w+2k) 2k/u
            let two_k_u = inv_u.scale(2.0 * k);
            acc.su = acc.su.clone() + term.clone() * q.clone();
            acc.suu = acc.suu.clone() + term * (q.sq() - (q.clone() * inv_u.clone()).scale(2.0));
            acc.sw = acc.sw.clone() + e.clone() * (c(1.0) - p.clone());
            acc.sww = acc.sww.clone() + e.clone() * (x.clone() * two_k_u.sq() - two_k_u.scale(2.0));
            acc.suw =
                acc.suw.clone() + e * (q * (c(1.0) - p) + (x * inv_u2.clone()).scale(2.0 * k));
        }
    };
    add_term(0.0, &mut acc);
    // Worst-case term-and-derivative bound for |k| = j over the whole input box.
    let bound = |j: f64| {
        let e = (-2.0 * j * (j - 1.0) / u_hi).exp();
        let m = 2.0 * j * (j + 1.0) / (u_lo * u_lo);
        let poly = (2.0 * j + 2.0)
            * (1.0
                + m
                + m * m
                + 2.0 * m / u_lo
                + (2.0 * j + 1.0) * 2.0 * j / u_lo * (1.0 + 2.0 * j / u_lo)
                + 4.0 * j / u_lo);
        2.0 * poly * e
    };
    let (tol, min_j) = stopping_rule::<T>(derivs);
    let mut j = 1.0;
    let mut tail = 0.0;
    for _ in 0..MAX_TERMS {
        add_term(j, &mut acc);
        add_term(-j, &mut acc);
        let next = bound(j + 1.0);
        let scale = acc.s.value().abs().max(f64::MIN_POSITIVE);
        if j >= min_j && next < tol * scale {
            // Point scalars carry no enclosure: skip the 60-term tail bound entirely.
            if T::is_enclosure() {
                tail = (1..=60).map(|i| bound(j + f64::from(i))).sum::<f64>() * 2.0;
            }
            break;
        }
        j += 1.0;
    }
    let acc = acc.widen(tail);
    let ln_u = u.ln();
    let w2 = w.sq();
    let base = [
        c(-HALF_LN_2PI) - ln_u.scale(1.5) - (w2.clone() * inv_u.clone()).scale(0.5),
        inv_u.scale(-1.5) + (w2.clone() * inv_u2.clone()).scale(0.5),
        -(w.clone() * inv_u.clone()),
        inv_u2.scale(1.5) - w2 * inv_u2.clone() * inv_u.clone(),
        w.clone() * inv_u2,
        -inv_u,
    ];
    acc.finish(base, derivs)
}

/// Large-time representation
/// `ln g = ln pi - pi^2 u / 2 + ln sum_{k>=1} k exp(-(k^2 - 1) pi^2 u / 2) sin(k pi w)`.
fn large_time<T: Real>(u: &T, w: &T, derivs: bool, u_lo: f64) -> BivariateDerivs<T> {
    let c = T::cst;
    let mut acc = Sums::<T>::new();
    let bound = |k: f64| {
        let e = (-(k * k - 1.0) * PI2_HALF * u_lo).exp();
        let a = k * k * PI2_HALF;
        let b = k * PI;
        k * e * (1.0 + a + a * a + b + b * b + a * b)
    };
    let (tol, min_k) = stopping_rule::<T>(derivs);
    let mut tail = 0.0;
    let mut k = 1.0;
    for _ in 0..MAX_TERMS {
        let e = u.scale(-(k * k - 1.0) * PI2_HALF).exp();
        let kpw = w.scale(k * PI);
        let s = kpw.sin();
        let term = (e.clone() * s.clone()).scale(k);
        acc.s = acc.s.clone() + term.clone();
        if derivs {
            let a = -(k * k - 1.0) * PI2_HALF;
            let cs = kpw.cos();
            acc.su = acc.su.clone() + term.scale(a);
            acc.suu = acc.suu.clone() + term.scale(a * a);
            acc.sw = acc.sw.clone() + (e.clone() * cs.clone()).scale(k * k * PI);
            acc.sww = acc.sww.clone() - (e.clone() * s).scale(k * (k * PI) * (k * PI));
            acc.suw = acc.suw.clone() + (e * cs).scale(k * a * k * PI);
        }
        let next = bound(k + 1.0);
        let scale = acc.s.value().abs().max(f64::MIN_POSITIVE);
        if k >= min_k && next < tol * scale {
            if T::is_enclosure() {
                tail = (1..=60).map(|i| bound(k + f64::from(i))).sum::<f64>() * 2.0;
            }
            break;
        }
        k += 1.0;
    }
    let acc = acc.widen(tail);
    let base = [
        c(special::LN_PI) - u.scale(PI2_HALF),
        c(-PI2_HALF),
        c(0.0),
        c(0.0),
        c(0.0),
        c(0.0),
    ];
    acc.finish(base, derivs)
}

/// Generic log-density of an upper-boundary hit at decision time `t` (not `rt`).
///
/// # Errors
/// Propagates [`log_g_series`] errors for enclosure scalars.
pub fn upper_lpdf_decision_time<T: Real>(t: &T, a: &T, w: &T, v: &T) -> IrResult<T> {
    let wp = T::cst(1.0) - w.clone();
    let u = t.clone() / a.sq();
    let lg = T::wiener_log_g(&u, &wp)?;
    Ok(-a.ln().scale(2.0) + v.clone() * a.clone() * wp - v.sq() * t.clone().scale(0.5) + lg)
}

/// Drift-quadratic decomposition `ln f = alpha + beta v - gamma v^2 / 2` of one trial.
///
/// Returns `(alpha, beta, gamma)`; `alpha` holds the (drift-independent) series.
///
/// # Errors
/// Propagates [`log_g_series`] errors for enclosure scalars.
pub fn drift_quadratic<T: Real>(t: &T, a: &T, w: &T, boundary: Boundary) -> IrResult<(T, T, T)> {
    let one = T::cst(1.0);
    let w_eff = match boundary {
        Boundary::Upper => one - w.clone(),
        Boundary::Lower => w.clone(),
    };
    let u = t.clone() / a.sq();
    let alpha = -a.ln().scale(2.0) + T::wiener_log_g(&u, &w_eff)?;
    let beta = match boundary {
        Boundary::Upper => a.clone() * (T::cst(1.0) - w.clone()),
        Boundary::Lower => -(a.clone() * w.clone()),
    };
    Ok((alpha, beta, t.clone()))
}

/// Exact `ln` Wiener first-passage density at the **upper** boundary (Stan convention).
///
/// Returns `-inf` when `rt <= ndt` (outside support) and `NaN` for invalid parameters.
#[must_use]
pub fn wiener_lpdf(rt: f64, a: f64, ndt: f64, w: f64, v: f64) -> f64 {
    wiener_lpdf_boundary(rt, a, ndt, w, v, Boundary::Upper)
}

/// Exact `ln` Wiener first-passage density at the given boundary.
#[must_use]
pub fn wiener_lpdf_boundary(rt: f64, a: f64, ndt: f64, w: f64, v: f64, boundary: Boundary) -> f64 {
    // Single negated conjunction: NaN parameters are rejected.
    if !(a > 0.0 && w > 0.0 && w < 1.0 && v.is_finite() && rt.is_finite() && ndt.is_finite()) {
        return f64::NAN;
    }
    let t = rt - ndt;
    if !(t > 0.0) {
        return f64::NEG_INFINITY;
    }
    let r = match boundary {
        Boundary::Upper => upper_lpdf_decision_time(&t, &a, &w, &v),
        Boundary::Lower => upper_lpdf_decision_time(&t, &a, &(1.0 - w), &(-v)),
    };
    r.unwrap_or(f64::NAN)
}

/// Exact zero-drift upper-boundary log-density at **decision time** `dt`.
#[must_use]
pub fn wiener_zero_drift_lpdf(dt: f64, a: f64, w: f64) -> f64 {
    wiener_lpdf(dt, a, 0.0, w, 0.0)
}

/// Bit-faithful port of `CmdStan` 2.40's 4-parameter `wiener_lpdf` (Navarro–Fuss with
/// `WIENER_ERR = 1e-6` term counts). Kept as a reference: it carries truncation error up
/// to `~1e-9` and underflows to `-inf` near the wall, unlike [`wiener_lpdf`].
#[must_use]
pub fn wiener_lpdf_cmdstan_compat(y: f64, alpha: f64, tau: f64, beta: f64, delta: f64) -> f64 {
    const WIENER_ERR: f64 = 0.000_001;
    let log_pi = PI.ln();
    let log_ten = 10f64.ln();
    let sqrt_pi = PI.sqrt();
    let sqrt_two_pi = (2.0 * PI).sqrt();
    let pi_times_wiener_err = PI * WIENER_ERR;
    let log_pi_log_wiener_err = log_pi - 6.0 * log_ten;
    let two_times_sqrt_two_pi_times_wiener_err = 2.0 * sqrt_two_pi * WIENER_ERR;
    let log_two_over_two_plus_log_sqrt_pi = 2f64.ln() / 2.0 + sqrt_pi.ln();
    let square_pi_over_two = (PI * PI) / 2.0;
    let two_times_log_sqrt_pi = 2.0 * sqrt_pi.ln();
    if y <= tau {
        return f64::NEG_INFINITY;
    }
    let one_minus_beta = 1.0 - beta;
    let alpha2 = alpha * alpha;
    let x = (y - tau) / alpha2;
    let sqrt_x = x.sqrt();
    let log_x = x.ln();
    let one_over_pi_times_sqrt_x = 1.0 / PI * sqrt_x;
    let kl = if pi_times_wiener_err * x < 1.0 {
        let kl = (-2.0 * sqrt_pi * (log_pi_log_wiener_err + log_x)).sqrt() / sqrt_x;
        if kl > one_over_pi_times_sqrt_x {
            kl
        } else {
            one_over_pi_times_sqrt_x
        }
    } else {
        one_over_pi_times_sqrt_x
    };
    let tmp_expr0 = two_times_sqrt_two_pi_times_wiener_err * sqrt_x;
    let ks = if tmp_expr0 < 1.0 {
        let ks = 2.0 + sqrt_x * (-2.0 * tmp_expr0.ln()).sqrt();
        let sqrt_x_plus_one = sqrt_x + 1.0;
        if ks > sqrt_x_plus_one {
            ks
        } else {
            sqrt_x_plus_one
        }
    } else {
        2.0
    };
    let mut tmp = 0.0;
    if ks < kl {
        let big_k = ks.ceil();
        let tmp_expr1 = (big_k - 1.0) / 2.0;
        let tmp_expr2 = tmp_expr1.ceil();
        let mut k = -tmp_expr1.floor();
        while k <= tmp_expr2 {
            tmp += (one_minus_beta + 2.0 * k)
                * (-((one_minus_beta + 2.0 * k).powi(2)) * 0.5 / x).exp();
            k += 1.0;
        }
        tmp = tmp.ln() - log_two_over_two_plus_log_sqrt_pi - 1.5 * log_x;
    } else {
        let big_k = kl.ceil();
        let mut k = 1.0;
        while k <= big_k {
            tmp +=
                k * (-(k * k) * (square_pi_over_two * x)).exp() * (k * PI * one_minus_beta).sin();
            k += 1.0;
        }
        tmp = tmp.ln() + two_times_log_sqrt_pi;
    }
    delta * alpha * one_minus_beta - delta * delta * x * alpha2 / 2.0 - alpha2.ln() + tmp
}

/// One observed trial (`rt` in seconds and the boundary hit).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WienerTrial {
    /// Response time.
    pub rt: f64,
    /// Boundary reached.
    pub boundary: Boundary,
}

/// One observed trial with per-trial boundary separation, non-decision time, starting bias,
/// and linear drift scaling `v_j = drift_scale * v` (matching Lean `GirsanovWiener`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrialVaryingWienerTrial {
    /// Response time.
    pub rt: f64,
    /// Boundary reached.
    pub boundary: Boundary,
    /// Trial-specific boundary separation `a_j > 0`.
    pub a: f64,
    /// Trial-specific non-decision time `ndt_j < rt`.
    pub ndt: f64,
    /// Trial-specific relative starting point `w_j in (0, 1)`.
    pub w: f64,
    /// Linear drift scaling `c_j` so trial `j` has drift `v_j = c_j * v` (`1.0` for unscaled).
    pub drift_scale: f64,
}

/// Drift-independent sufficient statistics of one person's trials at fixed or trial-varying
/// `(a_j, ndt_j, w_j, c_j)`:
/// `sum_j ln f_j = log_c + v * b - v^2 * t_sum / 2` for every shared drift `v`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WienerSeriesCache {
    /// Drift-independent constant (all series work lives here).
    pub log_c: f64,
    /// Linear drift coefficient `sum_j c_j * beta_j`.
    pub b: f64,
    /// Scaled total decision time `sum_j c_j^2 * (rt_j - ndt_j)`.
    pub t_sum: f64,
    /// Number of series evaluations performed (exactly one per trial, at construction).
    pub series_evaluations: usize,
}

impl WienerSeriesCache {
    /// Evaluate the series once per trial at fixed `(a, ndt, w)`.
    #[must_use]
    pub fn new(trials: &[WienerTrial], a: f64, ndt: f64, w: f64) -> Self {
        let mut log_c = 0.0;
        let mut b = 0.0;
        let mut t_sum = 0.0;
        for tr in trials {
            let t = tr.rt - ndt;
            let (al, be, ga) =
                drift_quadratic(&t, &a, &w, tr.boundary).unwrap_or((f64::NAN, f64::NAN, f64::NAN));
            log_c += al;
            b += be;
            t_sum += ga;
        }
        Self {
            log_c,
            b,
            t_sum,
            series_evaluations: trials.len(),
        }
    }

    /// Evaluate the series once per trial with per-trial `(a_j, ndt_j, w_j, drift_scale_j)`,
    /// collapsing heterogeneous condition trials into the exact same 3-scalar sufficient
    /// statistic with zero extra Navarro–Fuss series calls (Lean `GirsanovWiener.cache_sufficient`).
    #[must_use]
    pub fn new_trial_varying(trials: &[TrialVaryingWienerTrial]) -> Self {
        let mut log_c = 0.0;
        let mut b = 0.0;
        let mut t_sum = 0.0;
        for tr in trials {
            let t = tr.rt - tr.ndt;
            let (al, be, ga) = drift_quadratic(&t, &tr.a, &tr.w, tr.boundary).unwrap_or((
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ));
            log_c += al;
            b += tr.drift_scale * be;
            t_sum += tr.drift_scale * tr.drift_scale * ga;
        }
        Self {
            log_c,
            b,
            t_sum,
            series_evaluations: trials.len(),
        }
    }

    /// Total log-likelihood at drift `v` (no series calls).
    #[must_use]
    pub fn log_lik(&self, v: f64) -> f64 {
        self.log_c + v * self.b - 0.5 * v * v * self.t_sum
    }
}

/// Optional Gaussian regression link `y ~ N(m + beta1 * u1, sigma)` on the drift latent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaussianLink {
    /// Observed outcome.
    pub y: f64,
    /// Offset `m` (all other terms of the linear predictor).
    pub m: f64,
    /// Coefficient on the drift latent `u1`.
    pub beta1: f64,
    /// Residual standard deviation.
    pub sigma: f64,
}

/// Additive Gaussian drift prior `v = alpha1 + u1`, `u1 ~ N(0, tau1^2)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DriftPrior {
    /// Population drift intercept.
    pub alpha1: f64,
    /// Drift random-effect standard deviation.
    pub tau1: f64,
}

/// Result of [`collapse_wiener_drift_person`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DriftCollapse {
    /// `ln \int f_i(u1) du1` (Lebesgue measure on `u1`).
    pub log_marginal: f64,
    /// Conditional precision `Q`.
    pub q: f64,
    /// Conditional linear coefficient `h`; `u1 | rest ~ N(h / Q, 1 / Q)`.
    pub h: f64,
    /// Drift-independent series cache used (exposes the single series pass).
    pub cache: WienerSeriesCache,
}

impl DriftCollapse {
    /// Conditional mean `h / Q` of `u1`.
    #[must_use]
    pub fn cond_mean(&self) -> f64 {
        self.h / self.q
    }

    /// Conditional variance `1 / Q` of `u1`.
    #[must_use]
    pub fn cond_var(&self) -> f64 {
        1.0 / self.q
    }

    /// Exact conditional draw `u1 = h/Q + z / sqrt(Q)` from a standard normal `z`.
    #[must_use]
    pub fn restore(&self, z: f64) -> f64 {
        self.cond_mean() + z / self.q.sqrt()
    }
}

/// Generalized exact Girsanov additive-drift Gaussian elimination over any
/// [`WienerSeriesCache`] (fixed or trial-varying) and an arbitrary slice of
/// [`GaussianLink`] observations on `u1`, with zero extra Navarro–Fuss series calls.
#[must_use]
pub fn collapse_wiener_drift_general(
    cache: WienerSeriesCache,
    prior: DriftPrior,
    links: &[GaussianLink],
) -> DriftCollapse {
    let DriftPrior { alpha1, tau1 } = prior;
    let mut q = cache.t_sum + 1.0 / (tau1 * tau1);
    let mut h = cache.b - alpha1 * cache.t_sum;
    let mut k0 = cache.log_c + alpha1 * cache.b
        - 0.5 * alpha1 * alpha1 * cache.t_sum
        - tau1.ln()
        - HALF_LN_2PI;
    for l in links {
        let s2 = l.sigma * l.sigma;
        let r = l.y - l.m;
        q += l.beta1 * l.beta1 / s2;
        h += l.beta1 * r / s2;
        k0 += -0.5 * r * r / s2 - l.sigma.ln() - HALF_LN_2PI;
    }
    let log_marginal = k0 + 0.5 * h * h / q + HALF_LN_2PI - 0.5 * q.ln();
    DriftCollapse {
        log_marginal,
        q,
        h,
        cache,
    }
}

/// Exact Girsanov additive-drift Gaussian elimination for one person.
///
/// Integrates `u1` out of
/// `prod_j f(rt_j | a, ndt, w, alpha1 + u1) * N(u1 | 0, tau1^2) * [N(y | m + beta1 u1, sigma)]`.
#[must_use]
pub fn collapse_wiener_drift_person(
    trials: &[WienerTrial],
    a: f64,
    ndt: f64,
    w: f64,
    prior: DriftPrior,
    link: Option<GaussianLink>,
) -> DriftCollapse {
    let cache = WienerSeriesCache::new(trials, a, ndt, w);
    collapse_wiener_drift_general(cache, prior, link.as_slice())
}

/// Exponential-drift integration with **zero** extra series calls: integrates
/// `u1 ~ N(0, tau1^2)` out of `exp(cache.log_lik(exp(alpha1 + u1)))` (log-drift model),
/// optionally with a Gaussian regression link on `u1`, by mode-centred adaptive
/// Gauss–Legendre quadrature over the cached sufficient statistics.
#[must_use]
pub fn eval_wiener_log_drift_cached(
    cache: &WienerSeriesCache,
    prior: DriftPrior,
    link: Option<GaussianLink>,
) -> f64 {
    let DriftPrior { alpha1, tau1 } = prior;
    // Hoist constant log-normalizers (`cache.log_c`, `-ln(tau1) - HALF_LN_2PI`, optional
    // link `-ln(sigma) - HALF_LN_2PI`) and reciprocal scales out of the integrand; constant
    // shifts cancel identically in `phi(x) - phi(u)` (Lean `wiener_log_drift_hoist_eq`).
    let inv_tau1 = 1.0 / tau1;
    let inv_tau1_sq = inv_tau1 * inv_tau1;
    let half_t_sum = 0.5 * cache.t_sum;
    let mut const_shift = cache.log_c - tau1.ln() - HALF_LN_2PI;
    let link_pre = link.map(|l| {
        let inv_sigma = 1.0 / l.sigma;
        let inv_sigma_sq = inv_sigma * inv_sigma;
        const_shift -= l.sigma.ln() + HALF_LN_2PI;
        (
            l.y - l.m,
            l.beta1,
            inv_sigma,
            l.beta1 * inv_sigma_sq,
            l.beta1 * l.beta1 * inv_sigma_sq,
        )
    });
    let phi_var = |u: f64| {
        let v = (alpha1 + u).exp();
        let u_scaled = u * inv_tau1;
        let mut s = v * (cache.b - half_t_sum * v) - 0.5 * u_scaled * u_scaled;
        if let Some((r0, beta1, inv_sigma, _, _)) = link_pre {
            let r = (r0 - beta1 * u) * inv_sigma;
            s -= 0.5 * r * r;
        }
        s
    };
    let dphi = |u: f64| {
        let v = (alpha1 + u).exp();
        let vb = v * cache.b;
        let vt = v * v * cache.t_sum;
        let mut d = vb - vt - u * inv_tau1_sq;
        let mut dd = vb - 2.0 * vt - inv_tau1_sq;
        if let Some((r0, beta1, _, beta1_inv_s2, beta1_sq_inv_s2)) = link_pre {
            d += beta1_inv_s2 * (r0 - beta1 * u);
            dd -= beta1_sq_inv_s2;
        }
        (d, dd)
    };
    // Safeguarded Newton for the mode (phi is bounded above by a Gaussian of scale tau1).
    let mut lo = -60.0 * tau1 - 10.0;
    let mut hi = 60.0 * tau1 + 10.0;
    let mut u = 0.0;
    for _ in 0..200 {
        let (d, dd) = dphi(u);
        if d > 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let mut next = if dd < 0.0 { u - d / dd } else { f64::NAN };
        if !(next > lo && next < hi) {
            next = f64::midpoint(lo, hi);
        }
        if (next - u).abs() < 1e-14 * (1.0 + u.abs()) {
            u = next;
            break;
        }
        u = next;
    }
    let (_, dd) = dphi(u);
    let s = if dd < 0.0 { (-1.0 / dd).sqrt() } else { tau1 };
    let peak = phi_var(u);
    let integral = quadrature::integrate_peak(|x| (phi_var(x) - peak).exp(), u, s, 1e-15);
    const_shift + (peak + integral.ln())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_and_large_time_series_agree() {
        for &w in &[0.1, 0.35, 0.5, 0.8] {
            for &u in &[0.15, 0.3, 0.6, 1.2] {
                let s = small_time(&u, &w, true, u, u);
                let l = large_time(&u, &w, true, u);
                for i in 0..6 {
                    let tol = 1e-9 * (1.0 + l[i].abs());
                    assert!(
                        (s[i] - l[i]).abs() < tol,
                        "w={w} u={u} i={i}: {} vs {}",
                        s[i],
                        l[i]
                    );
                }
            }
        }
    }

    #[test]
    fn density_integrates_to_hitting_probability() {
        // P(lower hit) for zero drift = 1 - w; check \int_0^inf g(u|w) du.
        let w = 0.3;
        let total = quadrature::integrate_adaptive(
            |u| {
                if u <= 0.0 {
                    0.0
                } else {
                    log_g_series(&u, &w, false).unwrap()[0].exp()
                }
            },
            1e-9,
            40.0,
            1e-14,
        );
        assert!((total - (1.0 - w)).abs() < 1e-11, "{total}");
    }

    #[test]
    fn series_derivatives_match_finite_differences() {
        let f = |u: f64, w: f64| log_g_series(&u, &w, false).unwrap()[0];
        for &(u, w) in &[(0.05, 0.5), (0.4, 0.3), (2.0, 0.7)] {
            let d = log_g_series(&u, &w, true).unwrap();
            let h = 1e-5;
            let gu = (f(u + h, w) - f(u - h, w)) / (2.0 * h);
            let gw = (f(u, w + h) - f(u, w - h)) / (2.0 * h);
            let guu = (f(u + h, w) - 2.0 * f(u, w) + f(u - h, w)) / (h * h);
            let gww = (f(u, w + h) - 2.0 * f(u, w) + f(u, w - h)) / (h * h);
            let guw = (f(u + h, w + h) - f(u + h, w - h) - f(u - h, w + h) + f(u - h, w - h))
                / (4.0 * h * h);
            assert!((d[1] - gu).abs() < 1e-6 * (1.0 + gu.abs()));
            assert!((d[2] - gw).abs() < 1e-6 * (1.0 + gw.abs()));
            assert!(
                (d[3] - guu).abs() < 1e-3 * (1.0 + guu.abs()),
                "{} {guu}",
                d[3]
            );
            assert!((d[4] - guw).abs() < 1e-3 * (1.0 + guw.abs()));
            assert!((d[5] - gww).abs() < 1e-3 * (1.0 + gww.abs()));
        }
    }

    #[test]
    fn interval_series_encloses_point_values() {
        use crate::interval::Interval;
        for &(ul, uh, wl, wh) in &[
            (0.05, 0.07, 0.45, 0.55),
            (0.5, 0.9, 0.2, 0.3),
            (1.5, 3.0, 0.6, 0.9),
        ] {
            let ui = Interval { lo: ul, hi: uh };
            let wi = Interval { lo: wl, hi: wh };
            let e = log_g_series(&ui, &wi, true).unwrap();
            for a in 0..=8 {
                for b in 0..=8 {
                    let u = ul + (uh - ul) * f64::from(a) / 8.0;
                    let w = wl + (wh - wl) * f64::from(b) / 8.0;
                    let p = log_g_series(&u, &w, true).unwrap();
                    for i in 0..6 {
                        assert!(e[i].contains(p[i]), "i={i} u={u} w={w} {:?} {}", e[i], p[i]);
                    }
                }
            }
        }
    }
}
