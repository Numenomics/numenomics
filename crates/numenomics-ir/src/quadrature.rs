//! Gauss–Legendre quadrature: fixed rules, adaptive integration on an interval, and integration
//! of a peak over the whole line.
//!
//! Every routine is deterministic and WASM-clean.

use core::f64::consts::PI;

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
    fn adaptive_quadrature_gaussian() {
        let v = integrate_adaptive(|x| (-0.5 * x * x).exp(), -40.0, 40.0, 1e-15);
        assert!((v - (2.0 * core::f64::consts::PI).sqrt()).abs() < 1e-13);
    }
}
