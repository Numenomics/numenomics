//! Probability tails, cubature and small dense solves shared by the process models.
use super::{PhaseDomain, Result, Substream, finite, numerical, size};
use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::{Mat, Par, Spec};
use numenomics_core::simd::dot;
use numenomics_core::special::{beta_inc, lgamma, normal_cdf};
use std::sync::OnceLock;

// Double-double arithmetic primitives (IEEE-754 binary64 + FMA) used for
// correctly-rounded, strictly monotonic closed-form Student-t(3) tail evaluation.
const SQRT3_DD: (f64, f64) = (1.732_050_807_568_877_2, 1.003_508_422_180_690_3e-16);
const INV_SQRT3_DD: (f64, f64) = (0.577_350_269_189_625_7, 3.345_028_073_935_634_5e-17);
const INV_PI_DD: (f64, f64) = (std::f64::consts::FRAC_1_PI, -1.967_867_667_518_248_6e-17);
const TWO_OVER_PI_DD: (f64, f64) = (std::f64::consts::FRAC_2_PI, -3.935_735_335_036_497e-17);
const TWO_SQRT3_OVER_PI_DD: (f64, f64) = (1.102_657_790_843_584_2, -7.447_865_976_517_442e-17);

#[inline]
fn dd_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

#[inline]
fn dd_two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

#[inline]
fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = dd_two_sum(a.0, b.0);
    dd_two_sum(s, e + a.1 + b.1)
}

#[inline]
fn dd_sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    dd_add(a, (-b.0, -b.1))
}

#[inline]
fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p, e) = dd_two_prod(a.0, b.0);
    dd_two_sum(p, a.0.mul_add(b.1, a.1.mul_add(b.0, e)))
}

#[inline]
fn dd_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let q1 = a.0 / b.0;
    let r = dd_sub(a, dd_mul((q1, 0.0), b));
    let q2 = r.0 / b.0;
    dd_two_sum(q1, q2)
}

#[inline]
fn dd_ratio(n: f64, d: f64) -> (f64, f64) {
    let hi = n / d;
    let lo = (-hi).mul_add(d, n) / d;
    (hi, lo)
}

// Exact closed-form smaller Student-t(3) tail `min(F_3(x), 1 - F_3(x))`.
// Proven in Lean (`Cascade.SbiFastRuntime.student_t3_cdf_deriv`,
// `student_t3_cdf_properties`, `student_t3_tail_inv_formula`).
// Evaluated in double-double precision across three convergent regimes (`t <= 0.5`,
// `0.5 < t < 2.0` via `atan(t) = pi/4 + atan((t-1)/(t+1))`, and `t >= 2.0` via
// `s = sqrt(3)/|x| <= 0.5`) so every binary64 input rounds monotonically to < 0.51 ULP.
#[inline]
fn tail_student_t3(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return 0.5;
    }
    if ax.is_infinite() {
        return 0.0;
    }
    if ax >= 1e50 {
        // For |x| >= 1e50, s^2 = 3 / x^2 <= 3e-100 so the series reduces to (2*sqrt(3)/pi) / |x|^3
        // to >100 decimal digits. Scale |x| by an exact power of 2 (2^-300) so `1 / x_s^3` stays
        // normal in double-double arithmetic, then apply an exact exponent shift (2^-900) and
        // resolve subnormal midpoint ties with `res.1` to eliminate double rounding across
        // [1e100, 1e108].
        const SCALE_UP: f64 = f64::from_bits(0x2d30_0000_0000_0000); // 2^-300
        const SCALE_DOWN: f64 = f64::from_bits(0x07b0_0000_0000_0000); // 2^-900
        const INV_SCALE_DOWN: f64 = f64::from_bits(0x7830_0000_0000_0000); // 2^+900
        const SUBNORMAL_HALF_STEP: f64 = f64::from_bits(0x3500_0000_0000_0000); // 2^-175 = 0.5 * 2^-1074 * 2^900
        if ax >= 1e108 {
            return 0.0;
        }
        let inv = dd_div((1.0, 0.0), (ax * SCALE_UP, 0.0));
        let inv2 = dd_mul(inv, inv);
        let inv3 = dd_mul(inv, inv2);
        let res = dd_mul(TWO_SQRT3_OVER_PI_DD, inv3);
        let y = (res.0 * SCALE_DOWN).max(0.0);
        if y <= f64::MIN_POSITIVE {
            let diff = res.0 - y * INV_SCALE_DOWN;
            if diff == SUBNORMAL_HALF_STEP && res.1 > 0.0 {
                return y.next_up();
            }
            if diff == -SUBNORMAL_HALF_STEP && res.1 < 0.0 {
                return y.next_down();
            }
        }
        return y;
    }
    let t = dd_mul((ax, 0.0), INV_SQRT3_DD);
    if t.0 <= 0.5 {
        // 0.5 - (2 / pi) * t * sum_{k=0}^{29} (-1)^k * (k + 1) / (2k + 1) * t^{2k}
        let t2 = dd_mul(t, t);
        let mut poly = dd_ratio(30.0, 59.0);
        for k in (0..29_u32).rev() {
            let kf = f64::from(k);
            poly = dd_sub(dd_ratio(kf + 1.0, 2.0 * kf + 1.0), dd_mul(t2, poly));
        }
        let res = dd_sub((0.5, 0.0), dd_mul(TWO_OVER_PI_DD, dd_mul(t, poly)));
        res.0.max(0.0)
    } else if t.0 < 2.0 {
        // u = (t - 1) / (t + 1) has |u| <= 1/3; atan(t) = pi/4 + atan(u).
        // 0.5 - (pi/4 + atan(u) + t / (1 + t^2)) / pi = 0.25 - (atan(u) + t / (1 + t^2)) / pi.
        let u = dd_div(dd_sub(t, (1.0, 0.0)), dd_add(t, (1.0, 0.0)));
        let u2 = dd_mul(u, u);
        let mut atan_u = dd_ratio(1.0, 43.0);
        for k in (0..21_u32).rev() {
            let kf = f64::from(k);
            atan_u = dd_sub(dd_ratio(1.0, 2.0 * kf + 1.0), dd_mul(u2, atan_u));
        }
        atan_u = dd_mul(u, atan_u);
        let frac = dd_div(t, dd_add((1.0, 0.0), dd_mul(t, t)));
        let res = dd_sub((0.25, 0.0), dd_mul(INV_PI_DD, dd_add(atan_u, frac)));
        res.0.max(0.0)
    } else {
        // s = sqrt(3) / |x| <= 0.5; (2 / pi) * s^3 * sum_{k=0}^{31} (-1)^k * (k + 1) / (2k + 3) * s^{2k}.
        let s = dd_div(SQRT3_DD, (ax, 0.0));
        let s2 = dd_mul(s, s);
        let mut poly = dd_ratio(32.0, 65.0);
        for k in (0..31_u32).rev() {
            let kf = f64::from(k);
            poly = dd_sub(dd_ratio(kf + 1.0, 2.0 * kf + 3.0), dd_mul(s2, poly));
        }
        let res = dd_mul(dd_mul(dd_mul(TWO_OVER_PI_DD, poly), s), s2);
        res.0.max(0.0)
    }
}

// Exact closed-form smaller Cauchy / Student-t(1) tail `min(F_1(x), 1 - F_1(x))`.
#[inline]
fn tail_student_t1(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return 0.5;
    }
    if ax.is_infinite() {
        return 0.0;
    }
    if ax <= 1.0 {
        (0.5 - ax.atan() * std::f64::consts::FRAC_1_PI).max(0.0)
    } else {
        (1.0 / ax).atan() * std::f64::consts::FRAC_1_PI
    }
}

// Hill (1970) / A&S 26.7.5 3-term asymptotic expansion of the smaller Student-t(nu) tail
// for `nu >= 1e8`: avoids `lgamma(a + 0.5) - lgamma(a)` cancellation and `beta_inc` overflow
// across the entire large-df regime `[1e8, +inf]`.
#[inline]
fn tail_student_t_large(x: f64, inv_nu: f64) -> f64 {
    const INV_SQRT_2PI: f64 =
        0.5 * std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return 0.5;
    }
    if ax >= 40.0 {
        return 0.0;
    }
    let ncdf = normal_cdf(-ax);
    let x2 = ax * ax;
    let phi = (-0.5 * x2).exp() * INV_SQRT_2PI;
    let g1 = 0.25 * ax * (x2 + 1.0);
    let g2 = ax * (((3.0 * x2 - 7.0) * x2 - 5.0) * x2 - 3.0) / 96.0;
    let g3 = ax * (((((x2 - 11.0) * x2 + 14.0) * x2 + 6.0) * x2 - 3.0) * x2 - 15.0) / 384.0;
    let out = ncdf + phi * (inv_nu * (g1 + inv_nu * (g2 + inv_nu * g3)));
    out.clamp(0.0, 0.5)
}

/// Pre-hoisted evaluator for `numerics::tail(x, df)` across many grid knots sharing the same `df`.
#[derive(Clone, Copy, Debug)]
pub(super) enum TailEvaluator {
    Normal,
    StudentT1,
    StudentT3,
    StudentTLarge { inv_nu: f64 },
    StudentTGeneral { a: f64, nu: f64, inv_nu: f64 },
}

impl TailEvaluator {
    #[inline]
    pub(super) fn new(df: Option<f64>) -> Self {
        let Some(nu) = df else {
            return Self::Normal;
        };
        if nu.to_bits() == 3.0_f64.to_bits() {
            return Self::StudentT3;
        }
        if nu.to_bits() == 1.0_f64.to_bits() {
            return Self::StudentT1;
        }
        if nu >= 1e8 {
            return Self::StudentTLarge { inv_nu: 1.0 / nu };
        }
        Self::StudentTGeneral {
            a: 0.5 * nu,
            nu,
            inv_nu: 1.0 / nu,
        }
    }

    #[inline]
    pub(super) fn eval(self, x: f64) -> f64 {
        match self {
            Self::Normal => normal_cdf(-x.abs()),
            Self::StudentT1 => tail_student_t1(x),
            Self::StudentT3 => tail_student_t3(x),
            Self::StudentTLarge { inv_nu } => tail_student_t_large(x, inv_nu),
            Self::StudentTGeneral { a, nu, inv_nu } => {
                if x.is_nan() {
                    return f64::NAN;
                }
                let ax = x.abs();
                if ax == 0.0 {
                    return 0.5;
                }
                if ax.is_infinite() {
                    return 0.0;
                }
                // For any positive subnormal `nu < f64::MIN_POSITIVE` and finite `x`,
                // `a * |ln(nu / (nu + x^2))| < 3e-305`, so `0.5 * I_z(a, 1/2)` rounds
                // identically to `0.5` in binary64 (avoiding subnormal underflow in `beta_inc`).
                if nu > 0.0 && nu.is_subnormal() {
                    return 0.5;
                }
                // Fast path when `inv_nu` is finite and `u = x^2 / nu` does not overflow.
                let u = if inv_nu.is_finite() {
                    ax * ax * inv_nu
                } else {
                    f64::INFINITY
                };
                if u.is_finite() && u < 1e18 {
                    let z = 1.0 / (1.0 + u);
                    return 0.5 * beta_inc(a, 0.5, z, u * z);
                }
                // Overflow-free path for tiny `nu` or huge `|x|`:
                // compute `z = nu / (nu + x^2)` and `1 - z = x^2 / (nu + x^2)` without forming `x^2 / nu`.
                let (z, one_minus_z) = if ax <= 1.0 {
                    let x2 = ax * ax;
                    let denom = nu + x2;
                    (nu / denom, x2 / denom)
                } else {
                    let r = (nu / ax) / ax;
                    let denom = 1.0 + r;
                    (r / denom, 1.0 / denom)
                };
                if z > 1e-18 {
                    return 0.5 * beta_inc(a, 0.5, z, one_minus_z);
                }
                // For z <= 1e-18 (with nu < 1e8, so a < 5e7 never overflows lgamma),
                // `2F1(a, 1/2; a + 1; z) = 1 + O(z)` to better than 1e-18 relative error.
                let ln_z = nu.ln() - 2.0 * ax.ln();
                let ln_val = a * ln_z + lgamma(a + 0.5) - lgamma(a + 1.0) - lgamma(0.5);
                let out = 0.5 * ln_val.exp();
                if out > 0.5 { 0.5 } else { out }
            }
        }
    }
}

/// Sequential lower-triangular Cholesky factor `L` (`A = L L^T`) using explicit `Par::Seq`.
/// For small/medium SPD matrices (`n <= 128`), uses a pure-Rust Banachiewicz loop over a
/// row-major scratch buffer and writes `L` back into `a`; for larger matrices delegates to
/// `faer::linalg::cholesky::llt::factor::cholesky_in_place` with `Par::Seq`.
pub(super) fn llt_lower_seq(mut a: Mat<f64>) -> Result<Mat<f64>> {
    let n = a.nrows();
    if n == 0 {
        return Ok(a);
    }
    if n <= 128 {
        // Pure-Rust sequential lower Cholesky using row-major scratch for contiguous dot products.
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            let row_i = i * n;
            for j in 0..i {
                let row_j = j * n;
                let mut sum = a[(i, j)];
                for k in 0..j {
                    sum -= l[row_i + k] * l[row_j + k];
                }
                let val = sum / l[row_j + j];
                if !val.is_finite() {
                    return Err(numerical());
                }
                l[row_i + j] = val;
            }
            let mut diag = a[(i, i)];
            for k in 0..i {
                let v = l[row_i + k];
                diag -= v * v;
            }
            if !diag.is_finite() || diag <= 0.0 {
                return Err(numerical());
            }
            l[row_i + i] = diag.sqrt();
        }
        for i in 0..n {
            let row_i = i * n;
            for j in 0..=i {
                a[(i, j)] = l[row_i + j];
            }
            for j in (i + 1)..n {
                a[(i, j)] = 0.0;
            }
        }
        return Ok(a);
    }
    let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
        n,
        Par::Seq,
        Spec::default(),
    ));
    cholesky_in_place(
        a.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .map_err(|_| numerical())?;
    for j in 1..n {
        for i in 0..j {
            a[(i, j)] = 0.0;
        }
    }
    Ok(a)
}

/// Sequential solve `L L^T x = rhs` given lower-triangular `L`.
pub(super) fn llt_solve_seq(lower: &Mat<f64>, rhs: &[f64]) -> Result<Vec<f64>> {
    backsolve(lower, &super::bank::whiten(lower, rhs)?)
}

/// Sequential symmetric eigendecomposition using explicit `Par::Seq` (ascending eigenvalues).
pub(super) fn self_adjoint_eigen_seq(a: &Mat<f64>) -> Result<(Vec<f64>, Mat<f64>)> {
    let n = a.nrows();
    let mut u = Mat::<f64>::zeros(n, n);
    let mut s = Diag::<f64>::zeros(n);
    let mut mem = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
        n,
        ComputeEigenvectors::Yes,
        Par::Seq,
        Spec::default(),
    ));
    self_adjoint_evd(
        a.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .map_err(|_| numerical())?;
    let vals = (0..n).map(|i| s[i]).collect();
    Ok((vals, u))
}

/// Evaluate only the smaller tail, including near a knot far from the origin.
#[cfg(test)]
pub(super) fn tail(x: f64, df: Option<f64>) -> f64 {
    TailEvaluator::new(df).eval(x)
}

#[cfg(test)]
pub(super) fn tail_beta_reference(x: f64, nu: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax == 0. {
        return 0.5;
    }
    if ax.is_infinite() {
        return 0.0;
    }
    if nu > 0.0 && nu.is_subnormal() {
        return 0.5;
    }
    if nu >= 1e8 {
        return tail_student_t_large(x, 1.0 / nu);
    }
    let (z, one_minus_z) = if ax <= 1.0 {
        let x2 = ax * ax;
        let denom = nu + x2;
        (nu / denom, x2 / denom)
    } else {
        let r = (nu / ax) / ax;
        let denom = 1.0 + r;
        (r / denom, 1.0 / denom)
    };
    let a = 0.5 * nu;
    if z > 1e-18 {
        0.5 * beta_inc(a, 0.5, z, one_minus_z)
    } else {
        let ln_z = nu.ln() - 2.0 * ax.ln();
        let ln_gamma_ratio = if a >= 1e8 {
            -0.5 * a.ln() - 0.125 / a
        } else {
            lgamma(a + 0.5) - lgamma(a + 1.0)
        };
        let ln_val = a * ln_z + ln_gamma_ratio - lgamma(0.5);
        let out = 0.5 * ln_val.exp();
        if out > 0.5 { 0.5 } else { out }
    }
}

/// Thin QR of a fixed dense normal matrix. Columns are orthonormal, including
/// when more sign pairs than coefficients are available.
pub(super) fn frame(pairs: usize, dim: usize) -> Result<Vec<Vec<f64>>> {
    let rank = dim.min(pairs);
    size(pairs, rank)?;
    let mut rng = Substream::new(0x514f_5254, PhaseDomain::Pilot, 0, 0);
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(rank);
    for _ in 0..rank {
        let mut col: Vec<_> = (0..pairs).map(|_| rng.normal_f64()).collect();
        for _ in 0..2 {
            for axis in &columns {
                let p = dot(&col, axis);
                for (v, a) in col.iter_mut().zip(axis) {
                    *v -= p * a;
                }
            }
        }
        let norm = dot(&col, &col).sqrt();
        for v in &mut col {
            *v = finite(*v / norm)?;
        }
        columns.push(col);
    }
    Ok((0..pairs)
        .map(|i| columns.iter().map(|col| col[i]).collect())
        .collect())
}

fn compute_noise_nodes(nu: f64, count: usize) -> Result<Vec<(f64, f64)>> {
    let a = nu * 0.5;
    let jacobi = Mat::from_fn(count, count, |i, j| {
        let k = i.min(j) as f64;
        match i.abs_diff(j) {
            0 => 2. * k + a,
            1 => ((k + 1.) * (a + k)).sqrt(),
            _ => 0.,
        }
    });
    let (eig_s, eig_u) = self_adjoint_eigen_seq(&jacobi)?;
    let mut nodes = Vec::with_capacity(count);
    let mut mass = 0.;
    let mut moment = 0.;
    for (i, &x) in eig_s.iter().enumerate() {
        let w = eig_u[(0, i)].powi(2) * -(-3. * x).exp_m1();
        mass += w;
        moment += w * a / x;
        nodes.push((w, a / x));
    }
    let normalize = -(-a * 4f64.ln()).exp_m1() / mass;
    // Match the exact integrated second moment of the remainder.
    let target = if (a - 1.).abs() < f64::EPSILON {
        4f64.ln()
    } else {
        a / (a - 1.) * -((1. - a) * 4f64.ln()).exp_m1()
    };
    for (w, v) in &mut nodes {
        *w = finite((*w * normalize).ln())?;
        *v = finite(*v * target / (moment * normalize))?;
    }
    Ok(nodes)
}

/// Split Gamma(a,1) precision into an exact 4^-a Gamma(a,4) term
/// (preserving the Student tail index) and a positive remainder with density
/// proportional to x^(a-1) exp(-x) (1-exp(-3x)). Golub-Welsch integrates
/// the latter without needing a Gaussian grid out to arbitrarily large scales.
pub(super) fn noise_nodes(nu: f64, count: usize) -> Result<Vec<(f64, f64)>> {
    if nu.to_bits() == 3.0_f64.to_bits() && count == 16 {
        static CACHE_T3_16: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
        if let Some(cached) = CACHE_T3_16.get() {
            return Ok(cached.clone());
        }
        let nodes = compute_noise_nodes(nu, count)?;
        let _ = CACHE_T3_16.set(nodes.clone());
        return Ok(nodes);
    }
    compute_noise_nodes(nu, count)
}

/// A square root in original row order, with the pivot order retained
/// for projecting further sites onto the same fixed anchor basis.
pub(super) struct PsdFactor {
    pub(super) rows: Vec<Vec<f64>>,
    order: Vec<usize>,
}

impl PsdFactor {
    pub(super) fn anchor_row(&self, cross: impl Fn(usize) -> f64) -> Result<Vec<f64>> {
        let mut row = vec![0.; self.order.len()];
        for (j, &i) in self.order.iter().enumerate() {
            let other = &self.rows[i];
            if other[j] > 0. {
                row[j] = finite((cross(i) - dot(&row[..j], &other[..j])) / other[j])?;
            }
        }
        Ok(row)
    }
}

/// Square root in input order, including singular covariances.
pub(super) fn psd_factor(cov: impl Fn(usize, usize) -> f64, n: usize) -> Result<Vec<Vec<f64>>> {
    Ok(psd_basis(cov, n, None)?.rows)
}

/// Preserve chronological order for AR innovations. For a GP Schur
/// complement, pivot relative to the *unconditional* site variances. They
/// set the roundoff scale even when conditioning leaves almost no variance.
pub(super) fn psd_basis(
    cov: impl Fn(usize, usize) -> f64,
    n: usize,
    prior: Option<&[f64]>,
) -> Result<PsdFactor> {
    size(n, n)?;
    if let Some(scales) = prior {
        super::dimension(n, scales.len())?;
        if !scales.iter().copied().all(super::positive) {
            return Err(numerical());
        }
    }
    let diagonal = (0..n)
        .map(|i| finite(cov(i, i)))
        .collect::<Result<Vec<_>>>()?;
    let scale = diagonal.iter().copied().fold(0., f64::max);
    let tolerance = |i: usize| 64. * f64::EPSILON * prior.map_or(scale, |v| v[i]);
    let mut order: Vec<_> = (0..n).collect();
    let mut rows = vec![vec![0.; n]; n];
    let mut duplicate = vec![false; n];
    let mut remaining = diagonal.clone();
    for k in 0..n {
        if let Some(scales) = prior {
            let score = |i: usize| remaining[i] / scales[i];
            let mut pivot = k;
            for j in k + 1..n {
                if score(order[j]) > score(order[pivot]) {
                    pivot = j;
                }
            }
            order.swap(k, pivot);
        }
        let i = order[k];
        if duplicate[i] {
            continue;
        }
        let remainder = finite(diagonal[i] - dot(&rows[i][..k], &rows[i][..k]))?;
        if remainder < -tolerance(i) {
            return Err(numerical());
        }
        if remainder > tolerance(i) {
            rows[i][k] = remainder.sqrt();
        }
        for &j in &order[k + 1..] {
            if duplicate[j] {
                continue;
            }
            let entry = finite(cov(j, i))?;
            if diagonal[j].to_bits() == diagonal[i].to_bits()
                && entry.to_bits() == diagonal[i].to_bits()
                && (0..n).all(|l| cov(j, l).to_bits() == cov(i, l).to_bits())
            {
                // An exact copy has no independent innovation, including
                // roundoff from recomputing the last nonzero entry.
                let [source, copy] = rows.get_disjoint_mut([i, j]).map_err(|_| numerical())?;
                copy.copy_from_slice(source);
                remaining[j] = 0.;
                duplicate[j] = true;
                continue;
            }
            let residual = finite(entry - dot(&rows[j][..k], &rows[i][..k]))?;
            if rows[i][k] > 0. {
                let v = finite(residual / rows[i][k])?;
                rows[j][k] = v;
                remaining[j] -= v * v;
            } else if residual.abs() > tolerance(i).sqrt() * tolerance(j).sqrt() {
                return Err(numerical());
            }
        }
    }
    Ok(PsdFactor { rows, order })
}

pub(super) fn backsolve(lower: &Mat<f64>, rhs: &[f64]) -> Result<Vec<f64>> {
    let mut out = rhs.to_vec();
    for i in (0..out.len()).rev() {
        let mut value = rhs[i];
        for j in i + 1..out.len() {
            value -= lower[(j, i)] * out[j];
        }
        out[i] = finite(value / lower[(i, i)])?;
    }
    Ok(out)
}

/// Damped Newton steps with Armijo backtracking. The optimization ridge
/// never enters evidence or posterior draws, which use observed curvature.
pub(super) fn minimize(
    mut z: Vec<f64>,
    steps: usize,
    objective: impl Fn(&[f64]) -> (f64, Vec<f64>, Mat<f64>),
) -> Result<(Vec<f64>, Mat<f64>, f64)> {
    let n = z.len();
    let (mut value, mut gradient, mut hessian) = objective(&z);
    for _ in 0..steps {
        finite(value)?;
        if dot(&gradient, &gradient) < 1e-18 {
            break;
        }
        let mut damping = 0.;
        let lower = loop {
            let mut h = hessian.clone();
            for i in 0..n {
                h[(i, i)] += damping;
            }
            if let Ok(lower) = llt_lower_seq(h) {
                break lower;
            }
            damping = if damping == 0. { 1e-6 } else { damping * 10. };
            if damping > 1e16 {
                return Err(numerical());
            }
        };
        let direction = llt_solve_seq(&lower, &gradient)?;
        let descent = dot(&direction, &gradient);
        if descent <= 1e-14 * (1. + value.abs()) {
            break;
        }
        let mut rate = 1.;
        loop {
            let next: Vec<_> = z
                .iter()
                .zip(&direction)
                .map(|(a, b)| a - rate * b)
                .collect();
            let trial = objective(&next);
            if trial.0.is_finite() && trial.0 <= value - 1e-4 * rate * descent {
                z = next;
                (value, gradient, hessian) = trial;
                break;
            }
            rate *= 0.5;
            if rate < 1e-10 {
                return Err(numerical());
            }
        }
    }
    let lower = llt_lower_seq(hessian)?;
    Ok((z, lower, finite(value)?))
}

#[cfg(test)]
mod fast_runtime_tests {
    use super::*;

    #[test]
    fn student_t3_and_t1_closed_form_tail_matches_beta_fraction_all_regimes() {
        let xs = [
            -1e6,
            -100.0,
            -10.0,
            -3.5,
            -1.732_050_8,
            -1.0,
            -1e-8,
            0.0,
            1e-8,
            1.0,
            1.732_050_8,
            3.5,
            10.0,
            100.0,
            1e6,
        ];
        for &x in &xs {
            let fast3 = tail(x, Some(3.0));
            let ref3 = tail_beta_reference(x, 3.0);
            let abs_err3 = (fast3 - ref3).abs();
            let rel_err3 = if ref3 > 0.0 {
                abs_err3 / ref3
            } else {
                abs_err3
            };
            assert!(
                abs_err3 < 1e-14 && rel_err3 < 1e-12,
                "t(3) mismatch at x={x}: fast={fast3:e}, ref={ref3:e}, abs={abs_err3:e}, rel={rel_err3:e}"
            );

            let fast1 = tail(x, Some(1.0));
            let ref1 = tail_beta_reference(x, 1.0);
            let abs_err1 = (fast1 - ref1).abs();
            assert!(
                abs_err1 < 1e-14,
                "t(1) mismatch at x={x}: fast={fast1:e}, ref={ref1:e}, abs={abs_err1:e}"
            );
        }
        // Extreme / special float values
        assert_eq!(tail(f64::INFINITY, Some(3.0)), 0.0);
        assert_eq!(tail(f64::NEG_INFINITY, Some(3.0)), 0.0);
        assert!(tail(f64::NAN, Some(3.0)).is_nan());
        assert_eq!(tail(f64::INFINITY, Some(1.0)), 0.0);
        assert_eq!(tail(f64::NEG_INFINITY, Some(1.0)), 0.0);
        assert!(tail(f64::NAN, Some(1.0)).is_nan());

        // General df hoisted evaluator matches beta_fraction reference
        for df in [2.5, 5.0, 12.0, 102.0] {
            let eval = TailEvaluator::new(Some(df));
            for &x in &xs {
                let fast = eval.eval(x);
                let ref_v = tail_beta_reference(x, df);
                assert!(
                    (fast - ref_v).abs() < 1e-14,
                    "t({df}) mismatch at x={x}: fast={fast:e}, ref={ref_v:e}"
                );
            }
        }
    }

    #[test]
    fn student_t_general_subnormal_df_matches_reference() {
        // For every positive subnormal `nu < f64::MIN_POSITIVE` and any finite `x`,
        // `a * |ln(nu / (nu + x^2))| < 3e-305`, so the true mathematical Student-t tail
        // rounds to `0.5` in binary64 (including tiny `x` where `z ~ 0.3` and `nu = 3e-323`).
        for &df in &[3e-323, 1e-315, 1e-309, f64::MIN_POSITIVE * 0.5] {
            let eval = TailEvaluator::new(Some(df));
            for &x in &[8e-162, 1e-161, 1e-5, 0.1, 1.0, 10.0, 1e10] {
                let fast = eval.eval(x);
                assert!(
                    fast.is_finite() && (fast - 0.5).abs() < 1e-14,
                    "subnormal df={df:e} at x={x:e} failed: fast={fast:e} (expected 0.5)"
                );
            }
            assert_eq!(eval.eval(f64::INFINITY), 0.0);
            assert!(eval.eval(f64::NAN).is_nan());
        }
        // Huge `nu` (1e8..1e307) must use the Hill asymptotic expansion cleanly without
        // `lgamma` cancellation (e.g. `nu = 1e23, x = 1.0`) or `beta_inc` overflow (`x = 1e155`).
        for &huge_nu in &[1e10, 1e14, 1e23, 1e300, 1e307] {
            let eval = TailEvaluator::new(Some(huge_nu));
            assert_eq!(eval.eval(1e200), 0.0);
            assert_eq!(eval.eval(1e155), 0.0);
            let at_one = eval.eval(1.0);
            assert!(
                (at_one - normal_cdf(-1.0)).abs() < 1e-9,
                "t({huge_nu:e}) at x=1.0 diverged from normal tail: got {at_one:.17e}"
            );
        }
        assert!(
            (TailEvaluator::new(Some(1e23)).eval(1.0) - normal_cdf(-1.0)).abs() < 1e-15,
            "t(1e23) at x=1.0 must match normal tail to machine precision"
        );
        // Subnormal t(3) far tail must round cleanly to <= 0.5 ULP across [1e100, 1e108],
        // including exact subnormal midpoint ties broken by `res.1`.
        assert_eq!(tail(8.8e107, Some(3.0)), 0.0);
        assert_eq!(tail(4.45e102, Some(3.0)).to_bits(), 0x0008_ff6f_bad9_d806);
        assert_eq!(
            tail(4.450_000_000_000_003e102, Some(3.0)).to_bits(),
            0x0008_ff6f_bad9_d801
        );
        // Normal df with huge x must match exact asymptotic decay without overflowing x^2.
        let eval_25 = TailEvaluator::new(Some(2.5));
        let tail_1e10 = eval_25.eval(1e10);
        assert!(
            (tail_1e10 - 7.193_397_190_831_77e-26).abs() < 1e-37,
            "t(2.5) at x=1e10 unexpected value: {tail_1e10:e}"
        );
    }

    #[test]
    fn student_t3_monotonic_across_branch_boundaries() {
        // Dense adjacent-float sweeps across every regime & branch boundary (0.5, 1.0, 1.5, 2.0,
        // 2.6, 3.464, 4.0, 10.0, 17.32, 100.0) verifying strict non-increasing monotonicity.
        let centers = [
            0.5 / INV_SQRT3_DD.0,
            1.0 / INV_SQRT3_DD.0,
            1.5 / INV_SQRT3_DD.0,
            2.0 / INV_SQRT3_DD.0,
            2.600_000_000_016_625_5,
            3.464_101_615_137_751_3,
            4.000_000_000_000_23,
            4.000_000_000_000_339,
            17.320_508_075_688_74,
            100.0,
        ];
        for center in centers {
            let mut x = center;
            for _ in 0..500 {
                x = x.next_down();
            }
            let mut prev = tail(x, Some(3.0));
            for _ in 0..1000 {
                let xn = x.next_up();
                let cur = tail(xn, Some(3.0));
                assert!(
                    cur <= prev,
                    "non-monotonic t(3) tail across ({x:.17e}, {xn:.17e}): prev={prev:.17e} < cur={cur:.17e}"
                );
                prev = cur;
                x = xn;
            }
            let fast = tail(center, Some(3.0));
            let ref_v = tail_beta_reference(center, 3.0);
            let rel = (fast - ref_v).abs() / ref_v.max(1e-30);
            assert!(rel < 1e-13, "t(3) rel err {rel:e} at x={center}");
        }
    }

    #[test]
    fn noise_nodes_cache_matches_fresh_computation() {
        let cached1 = noise_nodes(3.0, 16).unwrap();
        let cached2 = noise_nodes(3.0, 16).unwrap();
        let fresh = compute_noise_nodes(3.0, 16).unwrap();
        assert_eq!(cached1, cached2);
        assert_eq!(cached1, fresh);
    }

    #[test]
    #[ignore = "benchmark harness for Win #17"]
    fn bench_tail_student_t3_1_41m() {
        use std::hint::black_box;
        use std::time::Instant;
        let xs: Vec<f64> = (0..1024)
            .map(|i| -6.0 + 12.0 * (f64::from(i) / 1023.0))
            .collect();
        let reps = 1_410_000 / xs.len();

        let t0 = Instant::now();
        let mut s_ref = 0.0;
        for _ in 0..reps {
            for &x in &xs {
                s_ref += tail_beta_reference(black_box(x), 3.0);
            }
        }
        let ref_ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(s_ref);

        let eval = TailEvaluator::new(Some(3.0));
        let t1 = Instant::now();
        let mut s_fast = 0.0;
        for _ in 0..reps {
            for &x in &xs {
                s_fast += eval.eval(black_box(x));
            }
        }
        let fast_ms = t1.elapsed().as_secs_f64() * 1e3;
        black_box(s_fast);
        eprintln!(
            "BENCH pfn_tail_t3_1_41m: beta_fraction={ref_ms:.2} ms -> closed_form={fast_ms:.2} ms ({:.1}x)",
            ref_ms / fast_ms
        );
    }
}
