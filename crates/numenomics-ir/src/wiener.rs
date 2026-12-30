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

/// Crossover normalized time `u = (y - tau) / alpha^2` between the small-time `erfcx`
/// reflection series and the large-time shifted spectral series for [`wiener_lccdf`].
pub const SURVIVAL_CROSSOVER_U: f64 = 0.25;

/// Small-time `erfcx` drift-tilt factored series for `ln S(u; w, mu)` (Lean
/// `NumenomicsPPL.WienerSurvival.wiener_erfcx_exponent_identity` and
/// `wiener_erfcx_image_exponent_identity`).
///
/// Uses the exact `k`-independent drift tilt factorization
/// `2 k mu - (delta - mu u)^2 / (2 u) = -delta^2 / (2 u) + mu * tilt - 0.5 * mu^2 * u`
/// (and its image-charge counterpart with `2 (k - w) mu`) so every `k`-dependent exponent
/// is `<= 0` and no `exp(2 k mu)` overflow can occur for arbitrarily large `|mu|`.
///
/// # Errors
/// Returns an error for interval enclosures whose `z`-bounds straddle `0` inside a branch.
pub fn wiener_log_survival_small_time<T: Real>(u: &T, w: &T, mu: &T) -> IrResult<T> {
    let u_hi = u.upper();
    let u_v = u.value();
    let w_v = w.value();
    let mu_v = mu.value();
    let mu_u_v = mu_v * u_v;

    // Choose truncation index K so exp(-(2K - 2)^2 / (2 u_hi)) < 1e-22 (minimum 5).
    let mut max_k: i32 = 5;
    while max_k < 500 {
        let d = f64::from(2 * max_k - 2);
        if -(d * d) / (2.0 * u_hi) < -52.0 {
            break;
        }
        max_k += 1;
    }

    // Check whether the k = 0 direct term straddles z = 0 (mean trajectory w + mu*u in (0, 1)).
    let straddles_k0 = !T::is_enclosure() && (-w_v < mu_u_v && mu_u_v < 1.0 - w_v);

    // Exact cancellation-free boundary exponents:
    //   e_up0 = -(1 - w - mu*u)^2 / (2u) <= 0
    //   e_lo0 = -(w + mu*u)^2 / (2u) <= 0
    //   e_lo0 - e_up0 = (0.5 - w - mu*u) / u
    //   e_up0 - e_lo0 = (mu*u + w - 0.5) / u
    // Compute `inv_sqrt_2u` once and set the dominant shifted exponent to exact `0` in its
    // winning branch rather than subtracting `e - c_shift`, eliminating 1-ULP cancellation
    // spikes while preserving exact derivatives of all orders (`Dual`, `Jet2`) and tight
    // `Interval` enclosures.
    let one_minus_w_v = 1.0 - w_v;
    let two_u = u.scale(2.0);
    let inv_u = u.recip();
    let inv_sqrt_2u = two_u.sqrt().recip();
    let mu_u = mu.clone() * u.clone();
    let one_minus_w = T::cst(1.0) - w.clone();
    let a_up0 = (one_minus_w.clone() - mu_u.clone()) * inv_sqrt_2u.clone();
    let a_lo0 = (w.clone() + mu_u.clone()) * inv_sqrt_2u.clone();
    let e_up0 = -a_up0.sq();
    let e_lo0 = -a_lo0.sq();
    let (c_shift, e_up_shift, e_lo_shift) =
        if straddles_k0 || (-w_v < mu_u_v && mu_u_v < one_minus_w_v) {
            (T::cst(0.0), e_up0, e_lo0)
        } else if mu_u_v >= one_minus_w_v {
            (
                e_up0,
                T::cst(0.0),
                (T::cst(0.5) - w.clone() - mu_u.clone()) * inv_u.clone(),
            )
        } else {
            (
                e_lo0,
                (mu_u.clone() + w.clone() - T::cst(0.5)) * inv_u.clone(),
                T::cst(0.0),
            )
        };

    // Evaluates `exp(pref - c_shift) * (Phi((d1 - mu*u)/sqrt(u)) - Phi((d0 - mu*u)/sqrt(u)))`
    // using the exact k-independent erfcx factorization. When `skip_unit` is true, omits the
    // leading `+1` from the k = 0 direct straddling term so the caller can use `ln_1p`.
    let eval_pair =
        |d1: T, d0: T, pref: T, delta_e1: T, delta_e0: T, skip_unit: bool| -> IrResult<T> {
            let a1 = (d1 - mu_u.clone()) * inv_sqrt_2u.clone();
            let a0 = (d0 - mu_u.clone()) * inv_sqrt_2u.clone();
            if T::is_enclosure()
                && ((a1.lower() < 0.0 && a1.upper() > 0.0)
                    || (a0.lower() < 0.0 && a0.upper() > 0.0))
            {
                return Err(invalid(
                    "small-time Wiener survival interval straddles erfcx sign boundary",
                ));
            }
            let e1 = e_up_shift.clone() - delta_e1;
            let e0 = e_lo_shift.clone() - delta_e0;
            if a1.value() <= 0.0 {
                let t1 = (e1.exp() * (-a1).erfcx_nonneg()).scale(0.5);
                let t0 = (e0.exp() * (-a0).erfcx_nonneg()).scale(0.5);
                Ok(t1 - t0)
            } else if a0.value() >= 0.0 {
                let t0 = (e0.exp() * a0.erfcx_nonneg()).scale(0.5);
                let t1 = (e1.exp() * a1.erfcx_nonneg()).scale(0.5);
                Ok(t0 - t1)
            } else {
                let t1 = (e1.exp() * a1.erfcx_nonneg()).scale(0.5);
                let t0 = (e0.exp() * (-a0).erfcx_nonneg()).scale(0.5);
                if skip_unit {
                    Ok(-(t1 + t0))
                } else {
                    let unit = (pref - c_shift.clone()).exp();
                    Ok(unit - t1 - t0)
                }
            }
        };

    let mut acc = T::cst(0.0);
    for k in -max_k..=max_k {
        let kf = f64::from(k);
        let two_k = 2.0 * kf;
        let d_dir_up = one_minus_w.add_f(-two_k);
        let d_dir_lo = (-w.clone()).add_f(-two_k);
        let pref_dir = mu.scale(two_k);
        let delta_e1_dir = if k == 0 {
            T::cst(0.0)
        } else {
            (T::cst(kf) - one_minus_w.clone()).scale(two_k) * inv_u.clone()
        };
        let delta_e0_dir = if k == 0 {
            T::cst(0.0)
        } else {
            (T::cst(kf) + w.clone()).scale(two_k) * inv_u.clone()
        };
        let skip_unit = straddles_k0 && k == 0;
        let dir = eval_pair(
            d_dir_up,
            d_dir_lo,
            pref_dir,
            delta_e1_dir,
            delta_e0_dir,
            skip_unit,
        )?;

        let d_img_up = w.add_f(1.0 - two_k);
        let d_img_lo = w.add_f(-two_k);
        let pref_img = (T::cst(kf) - w.clone()) * mu.scale(2.0);
        let delta_e1_img = if k == 1 {
            T::cst(0.0)
        } else {
            (T::cst(kf) - w.clone()).scale(2.0 * (kf - 1.0)) * inv_u.clone()
        };
        let delta_e0_img = if k == 0 {
            T::cst(0.0)
        } else {
            (T::cst(kf) - w.clone()).scale(two_k) * inv_u.clone()
        };
        let img = eval_pair(
            d_img_up,
            d_img_lo,
            pref_img,
            delta_e1_img,
            delta_e0_img,
            false,
        )?;

        acc = acc + (dir - img);
    }

    if straddles_k0 {
        Ok(acc.ln_1p())
    } else {
        Ok(c_shift + acc.ln())
    }
}

/// Overflow-free large-time spectral series for `ln S(u; w, mu)` (Lean
/// `NumenomicsPPL.WienerSurvival.wiener_large_time_shift_equiv`).
///
/// Factors out `M = max(-mu * w, mu * (1 - w))` as a constant shift so both inner
/// exponentials lie in `(0, 1]`, mode brackets lie in `(-1, 2]`, and all decay exponents
/// `-0.5 * (k^2 - 1) * pi^2 * u <= 0` for arbitrarily large `|mu|`.
pub fn wiener_log_survival_large_time<T: Real>(u: &T, w: &T, mu: &T) -> T {
    let u_lo = u.lower();
    let w_v = w.value();
    let mu_v = mu.value();
    // Constant shift M = max(-mu * w, mu * (1 - w)) cancels identically in the spectral
    // identity for all M in R, so treating it as a plain f64 preserves exact C^infinity
    // derivatives everywhere (including at mu = 0).
    let m_shift = if T::is_enclosure() {
        let e1 = -(mu.clone() * w.clone());
        let e2 = mu.clone() * (T::cst(1.0) - w.clone());
        e1.upper().max(e2.upper())
    } else {
        (-mu_v * w_v).max(mu_v * (1.0 - w_v))
    };

    let exp_lo = (-(mu.clone() * w.clone()) - T::cst(m_shift)).exp();
    let exp_hi = (mu.clone() * (T::cst(1.0) - w.clone()) - T::cst(m_shift)).exp();
    let bracket_odd = exp_lo.clone() + exp_hi.clone();
    let bracket_even = exp_lo - exp_hi;

    let mu2 = mu.sq();
    let reflect = !T::is_enclosure() && w_v > 0.5;
    let w_arg = if reflect {
        T::cst(1.0) - w.clone()
    } else {
        w.clone()
    };

    let mut acc = T::cst(0.0);
    let mut tail = 0.0_f64;
    for k in (1_u32..).take(MAX_TERMS) {
        let kf = f64::from(k);
        let k_pi = kf * PI;
        let decay = u.scale(-(kf * kf - 1.0) * PI2_HALF).exp();
        let mut sin_term = w_arg.scale(k_pi).sin();
        if reflect && k % 2 == 0 {
            sin_term = -sin_term;
        }
        let weight = sin_term.scale(2.0 * k_pi) / (mu2.clone() + T::cst(k_pi * k_pi));
        let bracket = if k % 2 == 1 {
            bracket_odd.clone()
        } else {
            bracket_even.clone()
        };
        acc = acc + weight * bracket * decay;

        let next_k = kf + 1.0;
        let next_decay = (-(next_k * next_k - 1.0) * PI2_HALF * u_lo).exp();
        let next_bound = (4.0 / (next_k * PI)) * next_decay;
        let scale = acc.value().abs().max(f64::MIN_POSITIVE);
        if k >= 3 && next_bound < POINT_REL_TOL * scale {
            if T::is_enclosure() {
                tail = (1..=30)
                    .map(|i| {
                        let kk = kf + f64::from(i);
                        (4.0 / (kk * PI)) * (-(kk * kk - 1.0) * PI2_HALF * u_lo).exp()
                    })
                    .sum::<f64>()
                    * 2.0;
            }
            break;
        }
    }

    if tail > 0.0 {
        acc = acc.widen_abs(tail);
    }

    let log_pref = T::cst(m_shift) - (mu2 + T::cst(PI * PI)) * u.scale(0.5);
    log_pref + acc.ln()
}

/// Exact normalized two-boundary Wiener log-survival `ln P(tau_{0,1} > u | w, mu)`
/// for `u > 0`, `w in (0, 1)`, and finite `mu`.
///
/// # Errors
/// Propagates enclosure errors when an interval leaves the valid parameter domain.
pub fn wiener_log_survival<T: Real>(u: &T, w: &T, mu: &T) -> IrResult<T> {
    let (u_lo, u_hi, w_lo, w_hi) = (u.lower(), u.upper(), w.lower(), w.upper());
    if !(w_lo > 0.0 && w_hi < 1.0 && mu.lower().is_finite() && mu.upper().is_finite()) {
        if T::is_enclosure() {
            return Err(invalid("Wiener survival parameter box leaves valid domain"));
        }
        return Ok(T::cst(f64::NAN));
    }
    if u_lo.is_nan() || u_hi.is_nan() {
        if T::is_enclosure() {
            return Err(invalid("decision-time box is NaN"));
        }
        return Ok(T::cst(f64::NAN));
    }
    if u_lo <= 0.0 {
        if T::is_enclosure() {
            if u_hi <= 0.0 {
                return Ok(T::cst(0.0));
            }
            return Err(invalid("decision-time box crosses u = 0"));
        }
        return Ok(T::cst(0.0));
    }
    if u.value() < SURVIVAL_CROSSOVER_U {
        wiener_log_survival_small_time(u, w, mu)
    } else {
        Ok(wiener_log_survival_large_time(u, w, mu))
    }
}

/// Generic log-survival probability `ln P(T > t | a, w, v)` at decision time `t = rt - ndt`.
///
/// # Domain convention
/// - `a > 0`, `w in (0, 1)`, `v` finite: valid parameters (`NaN` otherwise for point scalars).
/// - `t <= 0`: the process cannot have exited before `ndt`, so `P(T > t) = 1` and `ln S = 0.0`
///   with zero derivatives (matching shifted positive-support CCDFs in `numenomics`).
///
/// # Errors
/// Propagates [`wiener_log_survival`] errors for enclosure scalars.
pub fn wiener_lccdf_decision_time<T: Real>(t: &T, a: &T, w: &T, v: &T) -> IrResult<T> {
    if !(a.lower() > 0.0 && a.upper().is_finite()) {
        if T::is_enclosure() {
            return Err(invalid("boundary separation box leaves (0, +inf)"));
        }
        return Ok(T::cst(f64::NAN));
    }
    let u = t.clone() / a.sq();
    let mu = v.clone() * a.clone();
    wiener_log_survival(&u, w, &mu)
}

/// Exact right-censored two-boundary Wiener first-passage log-survival
/// `wiener_lccdf(rt, alpha, tau, beta, delta) = ln P(T > rt)`.
///
/// # Domain convention
/// - Requires `alpha > 0`, `tau >= 0`, `0 < beta < 1`, finite `delta` and `rt`; returns `NaN`
///   outside this parameter domain.
/// - When `rt <= tau`, no boundary crossing can occur before `tau`, so `P(T > rt) = 1` and
///   this function returns `0.0`.
#[must_use]
pub fn wiener_lccdf(rt: f64, alpha: f64, tau: f64, beta: f64, delta: f64) -> f64 {
    if !(alpha > 0.0
        && alpha.is_finite()
        && tau >= 0.0
        && tau.is_finite()
        && beta > 0.0
        && beta < 1.0
        && delta.is_finite()
        && rt.is_finite())
    {
        return f64::NAN;
    }
    let t = rt - tau;
    if !(t > 0.0) {
        return 0.0;
    }
    wiener_lccdf_decision_time(&t, &alpha, &beta, &delta).unwrap_or(f64::NAN)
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

    #[test]
    fn wiener_lccdf_small_and_large_time_agree_value_and_gradient() {
        use crate::scalar::Dual;
        for &w in &[0.01, 0.25, 0.5, 0.75, 0.99] {
            for &mu in &[-100.0, -15.0, -2.5, 0.0, 2.5, 15.0, 100.0] {
                for &u in &[0.15, SURVIVAL_CROSSOVER_U, 0.4] {
                    // C^0 value parity
                    let s_val = wiener_log_survival_small_time(&u, &w, &mu).unwrap();
                    let l_val = wiener_log_survival_large_time(&u, &w, &mu);
                    assert!(
                        s_val.is_finite() && l_val.is_finite(),
                        "u={u} w={w} mu={mu}"
                    );
                    let tol = 1e-11 * (1.0 + l_val.abs());
                    assert!(
                        (s_val - l_val).abs() < tol,
                        "value mismatch at u={u} w={w} mu={mu}: small={s_val} large={l_val} diff={}",
                        (s_val - l_val).abs()
                    );
                    // C^1 gradient parity w.r.t. (u, w, mu) at the crossover
                    if (u - SURVIVAL_CROSSOVER_U).abs() < 1e-12 {
                        let dirs = [
                            (
                                Dual::seed(u, 1.0),
                                Dual::constant(w),
                                Dual::constant(mu),
                                "u",
                            ),
                            (
                                Dual::constant(u),
                                Dual::seed(w, 1.0),
                                Dual::constant(mu),
                                "w",
                            ),
                            (
                                Dual::constant(u),
                                Dual::constant(w),
                                Dual::seed(mu, 1.0),
                                "mu",
                            ),
                        ];
                        for (du, dw, dmu, label) in dirs {
                            let ds = wiener_log_survival_small_time(&du, &dw, &dmu).unwrap();
                            let dl = wiener_log_survival_large_time(&du, &dw, &dmu);
                            let gtol = if mu.abs() > 20.0 {
                                1e-9 * (1.0 + dl.d.abs())
                            } else {
                                1e-12 * (1.0 + dl.d.abs())
                            };
                            assert!(
                                (ds.d - dl.d).abs() < gtol,
                                "grad mismatch ({label}) at u={u} w={w} mu={mu}: small={} large={}",
                                ds.d,
                                dl.d
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wiener_lccdf_integrates_with_upper_and_lower_lpdf_to_one() {
        let cases = [
            (1.2, 0.2, 0.5, 0.0, 0.35),
            (1.2, 0.2, 0.5, 0.0, 1.5),
            (1.5, 0.15, 0.3, 1.8, 0.6),
            (1.5, 0.15, 0.7, -2.5, 0.8),
            (0.8, 0.1, 0.05, 3.0, 0.25),
            (0.8, 0.1, 0.95, -3.0, 0.45),
            (2.0, 0.0, 0.4, 0.75, 1.2),
        ];
        for (alpha, tau, beta, delta, t_max) in cases {
            let hit_mass = quadrature::integrate_adaptive(
                |rt| {
                    if rt <= tau {
                        0.0
                    } else {
                        let fu = wiener_lpdf_boundary(rt, alpha, tau, beta, delta, Boundary::Upper)
                            .exp();
                        let fl = wiener_lpdf_boundary(rt, alpha, tau, beta, delta, Boundary::Lower)
                            .exp();
                        fu + fl
                    }
                },
                tau + 1e-9,
                t_max,
                1e-13,
            );
            let surv = wiener_lccdf(t_max, alpha, tau, beta, delta).exp();
            let total = hit_mass + surv;
            assert!(
                (total - 1.0).abs() < 1e-11,
                "alpha={alpha} tau={tau} beta={beta} delta={delta} t_max={t_max}: hit={hit_mass} surv={surv} total={total}"
            );
        }
    }

    #[test]
    fn wiener_lccdf_dual_and_jet2_match_finite_differences() {
        use crate::scalar::{Dual, Jet2};
        let cases = [
            (0.35, 1.2, 0.15, 0.4, 1.5),   // small-time (u ~ 0.139)
            (0.80, 1.2, 0.15, 0.6, -2.0),  // large-time (u ~ 0.451)
            (0.51, 1.2, 0.15, 0.3, 0.0),   // exact crossover (u = 0.25)
            (0.25, 1.5, 0.10, 0.02, 20.0), // extreme beta & large drift (mu = 30)
            (0.90, 1.5, 0.10, 0.98, -25.0),
        ];
        let h = 1e-6;
        for (rt, alpha, tau, beta, delta) in cases {
            let eval_f = |a: f64, ndt: f64, b: f64, d: f64| wiener_lccdf(rt, a, ndt, b, d);
            let eval_dual = |a: Dual<f64>, ndt: Dual<f64>, b: Dual<f64>, d: Dual<f64>| {
                let t = Dual::constant(rt) - ndt;
                wiener_lccdf_decision_time(&t, &a, &b, &d).unwrap()
            };
            let eval_jet = |a: Jet2<f64>, ndt: Jet2<f64>, b: Jet2<f64>, d: Jet2<f64>| {
                let t = Jet2::constant(rt) - ndt;
                wiener_lccdf_decision_time(&t, &a, &b, &d).unwrap()
            };

            let fd = [
                (eval_f(alpha + h, tau, beta, delta) - eval_f(alpha - h, tau, beta, delta))
                    / (2.0 * h),
                (eval_f(alpha, tau + h, beta, delta) - eval_f(alpha, tau - h, beta, delta))
                    / (2.0 * h),
                (eval_f(alpha, tau, beta + h, delta) - eval_f(alpha, tau, beta - h, delta))
                    / (2.0 * h),
                (eval_f(alpha, tau, beta, delta + h) - eval_f(alpha, tau, beta, delta - h))
                    / (2.0 * h),
            ];
            let duals = [
                eval_dual(
                    Dual::seed(alpha, 1.0),
                    Dual::constant(tau),
                    Dual::constant(beta),
                    Dual::constant(delta),
                ),
                eval_dual(
                    Dual::constant(alpha),
                    Dual::seed(tau, 1.0),
                    Dual::constant(beta),
                    Dual::constant(delta),
                ),
                eval_dual(
                    Dual::constant(alpha),
                    Dual::constant(tau),
                    Dual::seed(beta, 1.0),
                    Dual::constant(delta),
                ),
                eval_dual(
                    Dual::constant(alpha),
                    Dual::constant(tau),
                    Dual::constant(beta),
                    Dual::seed(delta, 1.0),
                ),
            ];
            let jets = [
                eval_jet(
                    Jet2::seed(alpha, 1.0),
                    Jet2::constant(tau),
                    Jet2::constant(beta),
                    Jet2::constant(delta),
                ),
                eval_jet(
                    Jet2::constant(alpha),
                    Jet2::seed(tau, 1.0),
                    Jet2::constant(beta),
                    Jet2::constant(delta),
                ),
                eval_jet(
                    Jet2::constant(alpha),
                    Jet2::constant(tau),
                    Jet2::seed(beta, 1.0),
                    Jet2::constant(delta),
                ),
                eval_jet(
                    Jet2::constant(alpha),
                    Jet2::constant(tau),
                    Jet2::constant(beta),
                    Jet2::seed(delta, 1.0),
                ),
            ];
            for i in 0..4 {
                let tol = 1e-8 * (1.0 + fd[i].abs());
                assert!(
                    (duals[i].d - fd[i]).abs() < tol,
                    "Dual grad[{i}] mismatch for ({rt},{alpha},{tau},{beta},{delta}): dual={} fd={}",
                    duals[i].d,
                    fd[i]
                );
                assert!(
                    (jets[i].d - duals[i].d).abs() < 1e-12 * (1.0 + duals[i].d.abs()),
                    "Jet2 grad[{i}] mismatch: jet={} dual={}",
                    jets[i].d,
                    duals[i].d
                );
                // Second derivative finite difference check using Dual first derivatives
                let h2 = 1e-5;
                let fd2 = match i {
                    0 => {
                        (eval_dual(
                            Dual::seed(alpha + h2, 1.0),
                            Dual::constant(tau),
                            Dual::constant(beta),
                            Dual::constant(delta),
                        )
                        .d - eval_dual(
                            Dual::seed(alpha - h2, 1.0),
                            Dual::constant(tau),
                            Dual::constant(beta),
                            Dual::constant(delta),
                        )
                        .d) / (2.0 * h2)
                    }
                    1 => {
                        (eval_dual(
                            Dual::constant(alpha),
                            Dual::seed(tau + h2, 1.0),
                            Dual::constant(beta),
                            Dual::constant(delta),
                        )
                        .d - eval_dual(
                            Dual::constant(alpha),
                            Dual::seed(tau - h2, 1.0),
                            Dual::constant(beta),
                            Dual::constant(delta),
                        )
                        .d) / (2.0 * h2)
                    }
                    2 => {
                        (eval_dual(
                            Dual::constant(alpha),
                            Dual::constant(tau),
                            Dual::seed(beta + h2, 1.0),
                            Dual::constant(delta),
                        )
                        .d - eval_dual(
                            Dual::constant(alpha),
                            Dual::constant(tau),
                            Dual::seed(beta - h2, 1.0),
                            Dual::constant(delta),
                        )
                        .d) / (2.0 * h2)
                    }
                    _ => {
                        (eval_dual(
                            Dual::constant(alpha),
                            Dual::constant(tau),
                            Dual::constant(beta),
                            Dual::seed(delta + h2, 1.0),
                        )
                        .d - eval_dual(
                            Dual::constant(alpha),
                            Dual::constant(tau),
                            Dual::constant(beta),
                            Dual::seed(delta - h2, 1.0),
                        )
                        .d) / (2.0 * h2)
                    }
                };
                let tol2 = 1e-6 * (1.0 + fd2.abs());
                assert!(
                    (jets[i].dd - fd2).abs() < tol2,
                    "Jet2 hess[{i}] mismatch for ({rt},{alpha},{tau},{beta},{delta}): jet={} fd2={}",
                    jets[i].dd,
                    fd2
                );
            }
        }
    }

    #[test]
    fn wiener_lccdf_extreme_drift_and_domain_edges() {
        // Extreme drift |mu| = |delta * alpha| up to 500: finite, <= 0, no Inf/NaN.
        for &mu in &[-500.0, -150.0, -100.0, 100.0, 150.0, 500.0] {
            for &beta in &[0.01, 0.5, 0.99] {
                for &u in &[0.001, 0.05, 0.25, 1.0, 10.0] {
                    let v = wiener_lccdf(u, 1.0, 0.0, beta, mu);
                    assert!(
                        v.is_finite() && v <= 0.0,
                        "non-finite or positive at u={u} beta={beta} mu={mu}: {v}"
                    );
                }
            }
        }
        // rt <= tau yields log S = 0.0; invalid parameters yield NaN.
        assert_eq!(wiener_lccdf(0.2, 1.0, 0.2, 0.5, 1.0), 0.0);
        assert_eq!(wiener_lccdf(0.1, 1.0, 0.2, 0.5, 1.0), 0.0);
        assert!(wiener_lccdf(0.5, 0.0, 0.1, 0.5, 1.0).is_nan());
        assert!(wiener_lccdf(0.5, 1.0, -0.1, 0.5, 1.0).is_nan());
        assert!(wiener_lccdf(0.5, 1.0, 0.1, 0.0, 1.0).is_nan());
        assert!(wiener_lccdf(0.5, 1.0, 0.1, 1.0, 1.0).is_nan());
        assert!(wiener_lccdf(0.5, 1.0, 0.1, 0.5, f64::NAN).is_nan());
    }

    #[test]
    fn wiener_lccdf_binary64_1ulp_cancellation_regressions() {
        use crate::interval::Interval;
        use crate::scalar::{Dual, Jet2};

        // Astra R2 non-straddling 1-ULP case (mu*u = 1.25 > 0.5): previously overflowed because
        // `c_shift` used `sqrt(0.5 / u)` while `e_up0` used `1 / sqrt(2 * u)`.
        let u = 1.8e-22_f64;
        let w = 0.5_f64;
        let mu = 6.944_444_444_444_444e21_f64;
        let val = wiener_log_survival_small_time(&u, &w, &mu).expect("f64 eval");
        let expected_dominant = -((1.0 - w - mu * u) / (2.0 * u).sqrt()).powi(2);
        assert!(
            val.is_finite() && val < 0.0 && (val - expected_dominant).abs() < 1e6,
            "unexpected f64 value at u={u:e}, mu={mu:e}: val={val} expected~{expected_dominant}"
        );

        let dual_u = wiener_log_survival_small_time(
            &Dual::seed(u, 1.0),
            &Dual::constant(w),
            &Dual::constant(mu),
        )
        .expect("Dual u");
        assert!(dual_u.v.is_finite() && dual_u.d.is_finite());
        assert_eq!(dual_u.v, val);

        let jet_mu = wiener_log_survival_small_time(
            &Jet2::constant(u),
            &Jet2::constant(w),
            &Jet2::seed(mu, 1.0),
        )
        .expect("Jet2 mu");
        assert!(jet_mu.v.is_finite() && jet_mu.d.is_finite() && jet_mu.dd.is_finite());
        assert_eq!(jet_mu.v, val);

        // Enclosure over a tight box strictly in the mu*u > 1 - w region must stay finite
        // and soundly enclose the point value.
        let iv = wiener_log_survival_small_time(
            &Interval {
                lo: u * (1.0 - 1e-12),
                hi: u * (1.0 + 1e-12),
            },
            &Interval { lo: w, hi: w },
            &Interval {
                lo: mu * (1.0 - 1e-12),
                hi: mu * (1.0 + 1e-12),
            },
        )
        .expect("Interval enclosure");
        assert!(
            iv.lo.is_finite() && iv.hi.is_finite() && iv.lo <= val && val <= iv.hi,
            "enclosure [{}, {}] failed to bound {val}",
            iv.lo,
            iv.hi
        );

        // Also cover Astra R1 boundary/straddle points in f64, Dual, and Jet2.
        for (u_r1, mu_r1) in [
            (7e-23_f64, 7.142_857_142_857_143e21_f64),
            (3e-23_f64, 1.666_666_666_666_666_4e22_f64),
        ] {
            let v = wiener_log_survival_small_time(&u_r1, &w, &mu_r1).expect("R1 f64");
            assert!(
                v.is_finite() && (v - (-std::f64::consts::LN_2)).abs() < 1e-4,
                "R1 f64 mismatch at u={u_r1:e}, mu={mu_r1:e}: {v}"
            );
            let d = wiener_log_survival_small_time(
                &Dual::constant(u_r1),
                &Dual::constant(w),
                &Dual::seed(mu_r1, 1.0),
            )
            .expect("R1 Dual");
            assert!(d.v.is_finite() && d.d.is_finite());
            let j = wiener_log_survival_small_time(
                &Jet2::constant(u_r1),
                &Jet2::constant(w),
                &Jet2::seed(mu_r1, 1.0),
            )
            .expect("R1 Jet2");
            assert!(j.v.is_finite() && j.d.is_finite() && j.dd.is_finite());
        }
    }
}
