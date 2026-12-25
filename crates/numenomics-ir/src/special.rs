//! Pure-Rust `f64` special functions and quadrature rules used across the crate.
//!
//! Every routine is deterministic, allocation-light, and WASM-clean. Accuracy targets are
//! a few ULPs relative (or `1e-15` absolute near zeros); the interval layer in
//! [`crate::interval`] widens these results by explicit safety slack.

use core::f64::consts::{FRAC_2_SQRT_PI, PI};

/// `0.5 * ln(2 pi)`.
pub const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;
/// `ln(pi)`.
pub const LN_PI: f64 = 1.144_729_885_849_400_2;

/// Numerically stable `ln(1 + e^x)`.
#[must_use]
pub fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + e^{-x})`.
#[must_use]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Numerically stable `ln sigmoid(x) = -softplus(-x)`.
#[must_use]
pub fn log_sigmoid(x: f64) -> f64 {
    -softplus(-x)
}

/// Numerically stable `ln(sum_i e^{x_i})`; returns `-inf` for an empty slice.
#[must_use]
pub fn logsumexp(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if m == f64::NEG_INFINITY || !m.is_finite() {
        return m;
    }
    let s: f64 = xs.iter().map(|&x| (x - m).exp()).sum();
    m + s.ln()
}

/// Error function `erf(x)` (relative accuracy a few ULPs).
///
/// Uses the all-positive-term series `erf(x) = 2x/sqrt(pi) e^{-x^2} sum (2x^2)^n / (2n+1)!!`
/// for `|x| < 2.5` (no cancellation) and the Lentz continued fraction for `erfc` beyond.
#[must_use]
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    let r = if ax < 2.5 {
        erf_series(ax)
    } else {
        1.0 - erfc_cf(ax)
    };
    if x < 0.0 { -r } else { r }
}

/// Complementary error function `erfc(x) = 1 - erf(x)` without cancellation for large `x`.
#[must_use]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 0.5 {
        1.0 - erf_series(x)
    } else if x < 2.5 {
        // erfc = 1 - erf loses at most ~2 decimal digits here; use the continued fraction
        // for x >= 1.5 where it converges in < 120 steps.
        if x >= 1.5 {
            erfc_cf(x)
        } else {
            1.0 - erf_series(x)
        }
    } else {
        erfc_cf(x)
    }
}

fn erf_series(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut n = 0.0;
    loop {
        n += 1.0;
        term *= 2.0 * x2 / (2.0 * n + 1.0);
        sum += term;
        if term < sum * 1e-17 || n > 400.0 {
            break;
        }
    }
    FRAC_2_SQRT_PI * x * (-x2).exp() * sum
}

/// `erfc(x)` for `x >= 1.5` via the modified Lentz continued fraction
/// `erfc(x) = e^{-x^2}/sqrt(pi) * 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))`.
///
/// Uses a 26-bit Veltkamp split `x = x_hi + x_lo` so `x_hi^2` is bit-exact in IEEE-754
/// `f64`, and factors `e^{-x^2} = (e^{-x^2/2})^2` so division by `f * sqrt(pi)` executes
/// in full 53-bit normal precision before a single multiplication into the subnormal tail
/// (`26.6 < x < 27.3`, down to `f64::from_bits(1)`).
fn erfc_cf(x: f64) -> f64 {
    if x > 28.0 {
        return 0.0;
    }
    let x_hi = f64::from_bits(x.to_bits() & !0x07FF_FFFF);
    let del = (x - x_hi) * (x + x_hi);
    let half_exp = (-0.5 * (x_hi * x_hi)).exp() * (-0.5 * del).exp();
    (half_exp / (erfc_cf_f(x) * PI.sqrt())) * half_exp
}

/// Continued-fraction denominator `f` of [`erfc_cf`] (`erfc(x) = e^{-x^2}/(f sqrt(pi))`),
/// kept separate so that `ln erfc(x) = -x^2 - ln f - ln sqrt(pi)` stays finite far beyond
/// the range where `erfc` itself underflows (`x >~ 38`).
fn erfc_cf_f(x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let mut f = x;
    if f == 0.0 {
        f = TINY;
    }
    let mut c = f;
    let mut d = 0.0;
    for k in 1..2000 {
        let a = f64::from(k) * 0.5;
        d = x + a * d;
        if d == 0.0 {
            d = TINY;
        }
        c = x + a / c;
        if c == 0.0 {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-17 {
            break;
        }
    }
    f
}

/// `ln erfc(z)` for `z >= 0` without cancellation or underflow.
fn log_erfc_nonneg(z: f64) -> f64 {
    if z < 1.5 {
        erfc(z).ln()
    } else {
        -z * z - erfc_cf_f(z).ln() - 0.5 * PI.ln()
    }
}

/// Stable `ln Phi(x)` for the standard normal CDF `Phi` (finite in both tails, including
/// `|x| = 20` and far beyond, where `ln Phi(-x)` would underflow through `erfc`).
#[must_use]
pub fn normal_lcdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 0.0 {
        // ln(1 - 0.5 erfc(x/sqrt2)); the subtracted term is at most 0.5.
        (-0.5 * erfc(x * core::f64::consts::FRAC_1_SQRT_2)).ln_1p()
    } else {
        -core::f64::consts::LN_2 + log_erfc_nonneg(-x * core::f64::consts::FRAC_1_SQRT_2)
    }
}

/// Stable `ln (1 - Phi(x))`; by symmetry `1 - Phi(x) = Phi(-x)`, so this is exactly
/// [`normal_lcdf`] at `-x`.
#[must_use]
pub fn normal_lccdf(x: f64) -> f64 {
    normal_lcdf(-x)
}

/// Stable `ln (e^a + e^b)` handling `-inf` endpoints and extreme separation without NaN.
#[must_use]
#[allow(clippy::float_cmp)]
pub fn log_add_exp(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a >= b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// Stable `ln (e^a - e^b)` for `b < a` (Stan `log_diff_exp`): `-inf` for `b == a`, `NaN`
/// for `b > a` (the difference is then non-positive and its logarithm undefined).
#[must_use]
#[allow(clippy::float_cmp)] // `b == a` is the exact boundary of the domain (difference zero).
pub fn log_diff_exp(a: f64, b: f64) -> f64 {
    if b < a {
        let d = b - a;
        if d > -core::f64::consts::LN_2 {
            a + (-d.exp_m1()).ln()
        } else {
            a + (-d.exp()).ln_1p()
        }
    } else if b == a {
        f64::NEG_INFINITY
    } else {
        f64::NAN
    }
}

/// Stirling correction `ln Gamma(x) - [(x - 1/2) ln x - x + ln sqrt(2 pi)]` for `x >= 10`.
fn stirling_tail(x: f64) -> f64 {
    let r = 1.0 / x;
    let r2 = r * r;
    r * (1.0 / 12.0
        + r2 * (-1.0 / 360.0
            + r2 * (1.0 / 1260.0
                + r2 * (-1.0 / 1680.0
                    + r2 * (1.0 / 1188.0 + r2 * (-691.0 / 360_360.0 + r2 * (1.0 / 156.0)))))))
}

/// `ln |Gamma(x)|` for real `x` (poles return `+inf`).
#[must_use]
pub fn lgamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x <= 0.0 && x.fract() == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.5 {
        // Reflection: Gamma(x) Gamma(1 - x) = pi / sin(pi x).
        let s = (PI * x).sin().abs();
        return LN_PI - s.ln() - lgamma(1.0 - x);
    }
    let mut z = x;
    let mut log_prod = 0.0;
    let mut prod = 1.0;
    while z < 10.0 {
        prod *= z;
        if prod > 1e250 {
            log_prod += prod.ln();
            prod = 1.0;
        }
        z += 1.0;
    }
    log_prod += prod.ln();
    (z - 0.5) * z.ln() - z + HALF_LN_2PI + stirling_tail(z) - log_prod
}

/// Factorial `n!` as `f64` for small `n`.
fn factorial(n: u32) -> f64 {
    (1..=n).fold(1.0, |acc, k| acc * f64::from(k))
}

/// Polygamma function `psi^{(n)}(x)` for `x > 0` and `n <= 6` (`n = 0` is the digamma).
///
/// Returns `NaN` for `x <= 0` or unsupported orders.
#[must_use]
pub fn polygamma(n: u32, x: f64) -> f64 {
    if !(x > 0.0) || n > 6 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return if n == 0 { f64::INFINITY } else { 0.0 };
    }
    // Bernoulli numbers B_{2k}, k = 1..=8.
    const B2K: [f64; 8] = [
        1.0 / 6.0,
        -1.0 / 30.0,
        1.0 / 42.0,
        -1.0 / 30.0,
        5.0 / 66.0,
        -691.0 / 2730.0,
        7.0 / 6.0,
        -3617.0 / 510.0,
    ];
    let mut z = x;
    let mut acc = 0.0;
    let nf = factorial(n);
    let sign_n = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
    let shift_to = 16.0 + f64::from(n);
    while z < shift_to {
        // psi^{(n)}(z) = psi^{(n)}(z + 1) - (-1)^n n! / z^{n+1}
        acc -= sign_n * nf / z.powi(i32::try_from(n + 1).unwrap_or(i32::MAX));
        z += 1.0;
    }
    let asym = if n == 0 {
        let mut s = z.ln() - 0.5 / z;
        let z2 = z * z;
        let mut zp = z2;
        for (k, b) in B2K.iter().enumerate() {
            let two_k = 2.0 * f64::from(u32::try_from(k + 1).unwrap_or(u32::MAX));
            s -= b / (two_k * zp);
            zp *= z2;
        }
        s
    } else {
        // (-1)^{n+1} [ (n-1)!/z^n + n!/(2 z^{n+1}) + sum_k B_{2k} (2k+n-1)! / ((2k)! z^{2k+n}) ]
        let ni = i32::try_from(n).unwrap_or(i32::MAX);
        let mut s = factorial(n - 1) / z.powi(ni) + nf / (2.0 * z.powi(ni + 1));
        for (k, b) in B2K.iter().enumerate() {
            let k1 = u32::try_from(k + 1).unwrap_or(u32::MAX);
            let num = factorial(2 * k1 + n - 1);
            let den = factorial(2 * k1) * z.powi(i32::try_from(2 * k1 + n).unwrap_or(i32::MAX));
            s += b * num / den;
        }
        -sign_n * s
    };
    asym + acc
}

/// Digamma `psi(x)`.
#[must_use]
pub fn digamma(x: f64) -> f64 {
    polygamma(0, x)
}

/// Gauss–Legendre nodes and weights on `[-1, 1]` (Newton iteration on `P_n`).
#[must_use]
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    let nf = n as f64;
    for i in 0..n.div_ceil(2) {
        let mut x = (PI * (i as f64 + 0.75) / (nf + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..100 {
            let (p, d) = legendre_with_derivative(n, x);
            dp = d;
            let dx = p / d;
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        let (_, d) = legendre_with_derivative(n, x);
        if d != 0.0 {
            dp = d;
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        nodes[i] = -x;
        nodes[n - 1 - i] = x;
        weights[i] = w;
        weights[n - 1 - i] = w;
    }
    if n % 2 == 1 {
        nodes[n / 2] = 0.0;
    }
    (nodes, weights)
}

fn legendre_with_derivative(n: usize, x: f64) -> (f64, f64) {
    let mut p0 = 1.0;
    let mut p1 = x;
    if n == 0 {
        return (1.0, 0.0);
    }
    for k in 2..=n {
        let kf = k as f64;
        let p2 = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
        p0 = p1;
        p1 = p2;
    }
    let nf = n as f64;
    let d = nf * (x * p1 - p0) / (x * x - 1.0);
    (p1, d)
}

/// Cached 15- and 30-point Gauss–Legendre nodes and weights on `[-1, 1]`.
///
/// Pure mathematical constants computed once via [`gauss_legendre`] (bit-exact with
/// uncached evaluation, zero per-call Newton/trig/heap work).
fn gl15_30() -> &'static (([f64; 15], [f64; 15]), ([f64; 30], [f64; 30])) {
    static CACHE: std::sync::OnceLock<(([f64; 15], [f64; 15]), ([f64; 30], [f64; 30]))> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let (x15v, w15v) = gauss_legendre(15);
        let (x30v, w30v) = gauss_legendre(30);
        let mut x15 = [0.0; 15];
        let mut w15 = [0.0; 15];
        let mut x30 = [0.0; 30];
        let mut w30 = [0.0; 30];
        x15.copy_from_slice(&x15v);
        w15.copy_from_slice(&w15v);
        x30.copy_from_slice(&x30v);
        w30.copy_from_slice(&w30v);
        ((x15, w15), (x30, w30))
    })
}

/// Globally adaptive Gauss–Legendre quadrature of `f` on `[a, b]`.
///
/// Each panel carries a 30-point estimate and the 15/30-point discrepancy as a
/// (pessimistic) error bound; the panel with the largest error is bisected until the total
/// error is below `rel_tol * |total|` or reaches the floating-point round-off floor
/// `64 eps * \int |f|`, so the routine always terminates.
#[must_use]
pub fn integrate_adaptive<F: FnMut(f64) -> f64>(mut f: F, a: f64, b: f64, rel_tol: f64) -> f64 {
    #[derive(Clone, Copy)]
    struct Panel {
        lo: f64,
        hi: f64,
        val: f64,
        err: f64,
        l1: f64,
    }
    struct ByErr(Panel);
    impl PartialEq for ByErr {
        fn eq(&self, o: &Self) -> bool {
            self.0.err.total_cmp(&o.0.err).is_eq()
        }
    }
    impl Eq for ByErr {}
    impl PartialOrd for ByErr {
        fn partial_cmp(&self, o: &Self) -> Option<core::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for ByErr {
        fn cmp(&self, o: &Self) -> core::cmp::Ordering {
            self.0.err.total_cmp(&o.0.err)
        }
    }
    const MAX_PANELS: usize = 20_000;
    let ((x15, w15), (x30, w30)) = gl15_30();
    let mut eval = |lo: f64, hi: f64| {
        let c = f64::midpoint(lo, hi);
        let h = 0.5 * (hi - lo);
        let mut coarse_sum = 0.0;
        for i in 0..15 {
            coarse_sum += w15[i] * f(c + h * x15[i]);
        }
        let coarse = coarse_sum * h;
        let (mut fine, mut l1) = (0.0, 0.0);
        for i in 0..30 {
            let v = w30[i] * f(c + h * x30[i]);
            fine += v;
            l1 += v.abs();
        }
        let val = fine * h;
        Panel {
            lo,
            hi,
            val,
            err: (val - coarse).abs(),
            l1: l1 * h.abs(),
        }
    };
    let first = eval(a, b);
    // Single-panel fast path: when the initial panel already meets tolerance, skip all
    // heap/Vec/sort allocations (Lean `IrQuadratureAndIntervalIdentities.single_panel_sorted_sum_eq_val`).
    if !(first.err.is_finite()
        && first.err > (rel_tol * first.val.abs()).max(64.0 * f64::EPSILON * first.l1))
    {
        return first.val;
    }
    let mut heap = std::collections::BinaryHeap::new();
    let (mut total, mut err, mut l1) = (first.val, first.err, first.l1);
    heap.push(ByErr(first));
    let mut panels = 1usize;
    while err.is_finite()
        && err > (rel_tol * total.abs()).max(64.0 * f64::EPSILON * l1)
        && panels < MAX_PANELS
    {
        let Some(ByErr(worst)) = heap.pop() else {
            break;
        };
        let mid = f64::midpoint(worst.lo, worst.hi);
        err -= worst.err;
        if !(mid > worst.lo.min(worst.hi) && mid < worst.lo.max(worst.hi)) {
            heap.push(ByErr(Panel { err: 0.0, ..worst }));
            continue;
        }
        let (p, q) = (eval(worst.lo, mid), eval(mid, worst.hi));
        total += p.val + q.val - worst.val;
        err = (err + p.err + q.err).max(0.0);
        l1 += p.l1 + q.l1 - worst.l1;
        heap.push(ByErr(p));
        heap.push(ByErr(q));
        panels += 1;
    }
    let mut parts: Vec<Panel> = heap.into_iter().map(|p| p.0).collect();
    parts.sort_by(|p, q| p.lo.total_cmp(&q.lo));
    parts.iter().map(|p| p.val).sum()
}

/// Integrate a unimodal, non-negative `f` peaked near `center` with curvature scale `scale`
/// over the whole real line: a core panel of `+-12 scale` followed by geometrically growing
/// outer panels until their contribution is below `rel_tol` of the running total.
#[must_use]
pub fn integrate_peak<F: FnMut(f64) -> f64>(
    mut f: F,
    center: f64,
    scale: f64,
    rel_tol: f64,
) -> f64 {
    let core = 12.0 * scale;
    let mut total = integrate_adaptive(&mut f, center - core, center + core, rel_tol);
    for dir in [-1.0, 1.0] {
        let mut inner = core;
        for _ in 0..200 {
            let outer = inner * 2.0;
            let (a, b) = if dir < 0.0 {
                (center - outer, center - inner)
            } else {
                (center + inner, center + outer)
            };
            let piece = integrate_adaptive(&mut f, a, b, rel_tol);
            total += piece;
            let edge = f(if dir < 0.0 { a } else { b });
            if piece <= rel_tol * 1e-3 * total && edge <= rel_tol * 1e-3 * total {
                break;
            }
            inner = outer;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_matches_reference_values() {
        // Reference values (Abramowitz & Stegun / high-precision).
        let cases = [
            (0.1, 0.112_462_916_018_284_9),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (3.0, 0.999_977_909_503_001_4),
        ];
        for (x, e) in cases {
            assert!((erf(x) - e).abs() < 4e-16, "erf({x})={} vs {e}", erf(x));
            assert!((erf(-x) + e).abs() < 4e-16);
        }
        assert!((erfc(3.0) - 2.209_049_699_858_544e-5).abs() < 1e-19);
        assert!((erfc(5.0) - 1.537_459_794_428_034_8e-12).abs() < 1e-25);
    }

    #[test]
    fn lgamma_and_polygamma_reference_values() {
        // Absolute accuracy ~2e-15 (cancellation between O(10) Stirling terms).
        assert!(lgamma(1.0).abs() < 4e-15);
        assert!(lgamma(2.0).abs() < 4e-15);
        assert!((lgamma(0.5) - 0.572_364_942_924_700_1).abs() < 4e-15);
        assert!((lgamma(10.5) - 13.940_625_219_403_763).abs() < 1e-13);
        assert!((lgamma(0.1) - 2.252_712_651_734_206).abs() < 1e-14);
        assert!((digamma(1.0) + 0.577_215_664_901_532_9).abs() < 1e-15);
        assert!((polygamma(1, 1.0) - core::f64::consts::PI.powi(2) / 6.0).abs() < 1e-14);
        assert!((polygamma(2, 1.0) + 2.404_113_806_319_188_5).abs() < 1e-13);
    }

    #[test]
    fn gauss_legendre_integrates_polynomials_exactly() {
        let (x, w) = gauss_legendre(12);
        for p in 0..23 {
            let q: f64 = x.iter().zip(&w).map(|(&x, &w)| w * x.powi(p)).sum();
            let exact = if p % 2 == 1 {
                0.0
            } else {
                2.0 / f64::from(p + 1)
            };
            assert!((q - exact).abs() < 1e-14, "degree {p}: {q} vs {exact}");
        }
    }

    #[test]
    fn normal_log_cdf_tails_and_symmetry() {
        // Reference values: Phi(0)=1/2, Phi(1)=0.8413447460685429, Phi(-1)=0.15865525393145707,
        // Phi(-20)=2.753624118662243e-89 (log = -203.905...), Phi(20)=1-2.75e-89.
        assert!((normal_lcdf(0.0) + core::f64::consts::LN_2).abs() < 1e-15);
        assert!((normal_lcdf(1.0) - 0.841_344_746_068_542_9f64.ln()).abs() < 1e-13);
        assert!((normal_lcdf(-1.0) - 0.158_655_253_931_457_07f64.ln()).abs() < 1e-13);
        let l20 = normal_lcdf(-20.0);
        assert!(l20.is_finite(), "ln Phi(-20) = {l20}");
        assert!(
            (l20 - (2.753_624_118_662_243e-89f64).ln()).abs() < 1e-9,
            "{l20}"
        );
        // Symmetry is exact by construction: lccdf(x) == lcdf(-x) bitwise.
        for x in [-20.0, -3.0, -0.7, 0.0, 0.7, 3.0, 20.0] {
            assert_eq!(normal_lccdf(x).to_bits(), normal_lcdf(-x).to_bits(), "{x}");
        }
        // Far-tail finiteness where erfc underflows (x = -40: ln Phi ~ -800.6).
        assert!(normal_lcdf(-40.0).is_finite());
        assert!(normal_lcdf(-40.0) < normal_lcdf(-20.0));
        // Monotone.
        assert!(normal_lcdf(-1.0) < normal_lcdf(0.0) && normal_lcdf(0.0) < normal_lcdf(1.0));
    }

    #[test]
    fn log_diff_exp_identity_and_edges() {
        let cases: [(f64, f64); 3] = [(0.3, -1.2), (-20.0, -21.0), (2.0, 1.999_999)];
        for (a, b) in cases {
            // For near-equal arguments the naive form loses precision; the expm1 form is
            // the reference there (checked against a + ln(-expm1(b-a))).
            let expect = if b - a > -0.5 {
                a + (-(b - a).exp_m1()).ln()
            } else {
                (a.exp() - b.exp()).ln()
            };
            let got = log_diff_exp(a, b);
            assert!((got - expect).abs() < 1e-12, "({a},{b}): {got} vs {expect}");
            assert!(
                (got.exp() - (a.exp() - b.exp())).abs() <= 1e-12 * a.exp(),
                "{a} {b}"
            );
        }
        assert_eq!(log_diff_exp(1.0, 1.0), f64::NEG_INFINITY);
        assert!(log_diff_exp(1.0, 2.0).is_nan());
        // Monotonicity in each argument on b < a.
        assert!(log_diff_exp(1.0, 0.0) < log_diff_exp(2.0, 0.0));
        assert!(log_diff_exp(2.0, -1.0) > log_diff_exp(2.0, 0.0));
        // Close arguments stay accurate through expm1.
        let d = log_diff_exp(0.0, -1e-9);
        assert!((d - (-(-1e-9f64).exp_m1()).ln()).abs() < 1e-15, "{d}");
    }

    #[test]
    fn adaptive_quadrature_gaussian() {
        let v = integrate_adaptive(|x| (-0.5 * x * x).exp(), -40.0, 40.0, 1e-15);
        assert!((v - (2.0 * core::f64::consts::PI).sqrt()).abs() < 1e-13);
    }
}
