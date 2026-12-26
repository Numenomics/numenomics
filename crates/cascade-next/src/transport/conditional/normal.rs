//! Look for a common normal of quadratic slices. See Pudding's FiberNormal.lean.
use super::{Density, Substream, gradient, norm2};
use crate::transport::normal as gaussian;
use numenomics_core::simd::dot;
use std::f64::consts::PI;

fn unit(mut v: Vec<f64>) -> Option<Vec<f64>> {
    let length = norm2(&v).sqrt();
    if !length.is_finite() || length < 1e-10 {
        return None;
    }
    for x in &mut v {
        *x /= length;
    }
    Some(v)
}

fn tangent(rng: &mut Substream, axis: &[f64]) -> Option<Vec<f64>> {
    let mut v = gaussian(rng, axis.len());
    let projection = dot(&v, axis);
    for (x, a) in v.iter_mut().zip(axis) {
        *x -= projection * a;
    }
    unit(v)
}

struct Probe<'a, T> {
    target: &'a T,
    x: Vec<f64>,
    base: Vec<f64>,
}

impl<'a, T: Density> Probe<'a, T> {
    fn new(target: &'a T, x: Vec<f64>) -> Option<Self> {
        let base = gradient(target, &x)?;
        Some(Self { target, x, base })
    }

    fn difference(&self, v: &[f64]) -> Option<Vec<f64>> {
        let at = |s: f64| {
            let point: Vec<_> = self.x.iter().zip(v).map(|(x, w)| x + s * w).collect();
            gradient(self.target, &point)
        };
        let mut delta = at(1.)?;
        for ((x, y), z) in delta.iter_mut().zip(at(-1.)?).zip(&self.base) {
            *x = (*x - z) + (y - z);
        }
        Some(delta)
    }

    // Opposite endpoints have opposite signs by symmetry. A root need not
    // be a tangent, hence the independent agreement and residual checks.
    fn root(&self, rng: &mut Substream) -> Option<Vec<f64>> {
        let first = unit(gaussian(rng, self.x.len()))?;
        let second = tangent(rng, &first)?;
        let sign = dot(&first, &self.difference(&first)?).is_sign_positive();
        let (mut lo, mut hi) = (0., PI);
        let mut delta = Vec::new();
        for _ in 0..52 {
            let angle = f64::midpoint(lo, hi);
            let (s, c) = angle.sin_cos();
            let v: Vec<_> = first
                .iter()
                .zip(&second)
                .map(|(a, b)| a * c + b * s)
                .collect();
            delta = self.difference(&v)?;
            if dot(&delta, &v).is_sign_positive() == sign {
                lo = angle;
            } else {
                hi = angle;
            }
        }
        let mut axis = unit(delta)?;
        let peak = axis.iter().max_by(|a, b| a.abs().total_cmp(&b.abs()))?;
        if peak.is_sign_negative() {
            for x in &mut axis {
                *x = -*x;
            }
        }
        Some(axis)
    }
}

fn parallel(axis: &[f64], signal: &[f64]) -> bool {
    let scale = dot(axis, signal);
    let error: f64 = axis
        .iter()
        .zip(signal)
        .map(|(a, s)| (s - a * scale).powi(2))
        .sum();
    error <= 1e-16 * norm2(signal)
}

fn confirm(target: &impl Density, axis: &[f64], rng: &mut Substream) -> Option<()> {
    for _ in 0..4 {
        let mut anchor = gaussian(rng, axis.len());
        for v in &mut anchor {
            *v *= 0.25;
        }
        let probe = Probe::new(target, anchor)?;
        let signal = probe.difference(&tangent(rng, axis)?)?;
        if norm2(&signal) < 1e-16 || !parallel(axis, &signal) {
            return None;
        }
    }
    Some(())
}

pub(super) fn find(
    target: &impl Density,
    d: usize,
    rng: &mut Substream,
    oblique: bool,
) -> Option<Vec<f64>> {
    for i in 0..d {
        let mut axis = vec![0.; d];
        axis[i] = 1.;
        if confirm(target, &axis, rng).is_some() {
            return Some(axis);
        }
    }
    if !oblique {
        return None;
    }
    let mut candidates: Vec<Vec<f64>> = Vec::new();
    for trial in 0..12 {
        let mut anchor = vec![0.; d];
        if trial % 2 == 1 {
            anchor = gaussian(rng, d);
            for x in &mut anchor {
                *x *= 0.25;
            }
        }
        let probe = Probe::new(target, anchor)?;
        if let Some(axis) = probe.root(rng) {
            if candidates.iter().any(|a| parallel(a, &axis))
                && confirm(target, &axis, rng).is_some()
            {
                return Some(axis);
            }
            candidates.push(axis);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhaseDomain;

    struct Polynomial;
    impl Density for Polynomial {
        fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
            let (t, y) = (x[0], x[1]);
            if let Some(g) = gradient {
                g[0] = -t * (1. + y * y) - t.powi(3);
                g[1] = -y * (1. + t * t);
            }
            -0.5 * (t * t + y * y + (t * y).powi(2)) - 0.25 * t.powi(4)
        }
    }

    #[test]
    fn false_root_and_flat_anchor_do_not_certify_an_axis() {
        let v = [1., -2.];
        let f = Probe::new(&Polynomial, vec![1., 2.5])
            .unwrap()
            .difference(&v)
            .unwrap();
        assert!(
            dot(&f, &v).abs() < 1e-12 && (f[0] - 6.).abs() < 1e-12 && (f[1] - 3.).abs() < 1e-12
        );
        let mut rng = Substream::new(772, PhaseDomain::Pilot, 9, 0);
        assert!(confirm(&Polynomial, &unit(f).unwrap(), &mut rng).is_none());
        let flat = Probe::new(&Polynomial, vec![0.; 2])
            .unwrap()
            .difference(&v)
            .unwrap();
        assert!(unit(flat).is_none());
        assert!(confirm(&Polynomial, &[1., 0.], &mut rng).is_some());
    }

    struct Rotated;
    impl Density for Rotated {
        fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
            let t = 0.6 * x[0] + 0.8 * x[1];
            let y = 0.8 * x[0] - 0.6 * x[1];
            let precision = (-t).exp();
            if let Some(g) = gradient {
                let gt = -t + 0.5 * (precision * y * y - 1.);
                let gy = -precision * y;
                g[0] = 0.6 * gt + 0.8 * gy;
                g[1] = 0.8 * gt - 0.6 * gy;
            }
            -0.5 * (t * t + t + precision * y * y)
        }
    }
    #[test]
    fn recovers_oblique_normal() {
        let mut rng = Substream::new(54, PhaseDomain::Pilot, 9, 0);
        assert!(find(&Rotated, 2, &mut rng, false).is_none());
        let axis = find(&Rotated, 2, &mut rng, true).unwrap();
        assert!(parallel(&axis, &[0.6, 0.8]));
    }
}
