//! A polynomial conditional mean and log-linear conditional precision.
pub(super) mod grid;
mod normal;
use super::{Density, Substream, norm2};
use numenomics_ir::linalg::{cholesky_f64, solve_lower, solve_upper_t};

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn gradient(target: &impl Density, x: &[f64]) -> Option<Vec<f64>> {
    let mut g = vec![0.; x.len()];
    let lp = target.evaluate(x, Some(&mut g));
    (lp.is_finite() && g.iter().all(|v| v.is_finite())).then_some(g)
}

// Approximate ∇Δ log p. For a quartic ridge, differencing this vector at
// two locations cancels all cubic terms and leaves the ridge direction.
fn trace_gradient(target: &impl Density, x: &[f64]) -> Option<Vec<f64>> {
    let base = gradient(target, x)?;
    let mut a = vec![0.; x.len()];
    let mut y = x.to_vec();
    for i in 0..x.len() {
        for h in [-0.25, 0.25] {
            y[i] = x[i] + h;
            for ((v, g), b) in a.iter_mut().zip(gradient(target, &y)?).zip(&base) {
                *v += g - b;
            }
        }
        y[i] = x[i];
    }
    Some(a)
}

struct Frame {
    u: Vec<f64>,
    basis: Vec<Vec<f64>>,
}

impl Frame {
    fn new(mut u: Vec<f64>) -> Option<Self> {
        let n = norm2(&u).sqrt();
        if !n.is_finite() || n < 1e-10 {
            return None;
        }
        for x in &mut u {
            *x /= n;
        }
        // Trailing columns of a Householder reflection span the orthogonal fiber.
        let mut v = u.clone();
        v[0] += v[0].signum();
        let factor = 2. / norm2(&v);
        let basis = (1..u.len())
            .map(|i| {
                let mut b: Vec<_> = v.iter().map(|x| -factor * v[i] * x).collect();
                b[i] += 1.;
                b
            })
            .collect();
        Some(Self { u, basis })
    }

    fn point(&self, t: f64, y: &[f64]) -> Vec<f64> {
        let mut x: Vec<_> = self.u.iter().map(|v| t * v).collect();
        for (c, b) in y.iter().zip(&self.basis) {
            for (v, w) in x.iter_mut().zip(b) {
                *v += c * w;
            }
        }
        x
    }

    fn slice(&self, target: &impl Density, t: f64) -> Option<Slice> {
        let n = self.basis.len();
        let center = self.point(t, &[]);
        let g = gradient(target, &center)?;
        let mut mean: Vec<_> = self.basis.iter().map(|b| dot(b, &g)).collect();
        let mut lower = vec![0.; n * n];
        for (i, b) in self.basis.iter().enumerate() {
            for h in [-1., 1.] {
                let x: Vec<_> = center.iter().zip(b).map(|(v, w)| v + h * w).collect();
                let g = gradient(target, &x)?;
                for (j, a) in self.basis.iter().enumerate().take(i + 1) {
                    lower[i * n + j] -= h * 0.5 * dot(a, &g);
                }
            }
        }
        cholesky_f64(&mut lower, n).ok()?;
        let log_det: f64 = (0..n).map(|i| lower[i * (n + 1)].ln()).sum();
        solve_lower(&lower, n, &mut mean);
        solve_upper_t(&lower, n, &mut mean);
        if !mean.iter().all(|x| x.is_finite()) {
            return None;
        }
        let marginal = target.evaluate(&self.point(t, &mean), None) - log_det;
        marginal.is_finite().then_some(Slice {
            lower,
            mean,
            log_det,
            marginal,
        })
    }
}

struct Slice {
    lower: Vec<f64>,
    mean: Vec<f64>,
    log_det: f64,
    marginal: f64,
}

pub(super) struct Conditional {
    frame: Frame,
    center: f64,
    scale: f64,
    beta: f64,
    middle: Slice,
    linear: Vec<f64>,
    quadratic: Vec<f64>,
}

impl Conditional {
    fn fit(target: &impl Density, direction: Vec<f64>) -> Option<Self> {
        let frame = Frame::new(direction)?;
        let left = frame.slice(target, -1.)?;
        let middle = frame.slice(target, 0.)?;
        let right = frame.slice(target, 1.)?;
        let precision = 2. * middle.marginal - left.marginal - right.marginal;
        if !precision.is_finite() || precision <= 1e-10 {
            return None;
        }
        let center = (right.marginal - left.marginal) / (2. * precision);
        let scale = 1. / precision.sqrt();
        let beta =
            (right.log_det - left.log_det) / f64::from(u32::try_from(frame.basis.len()).ok()?);
        let (linear, quadratic) = left
            .mean
            .iter()
            .zip(&right.mean)
            .zip(&middle.mean)
            .map(|((l, r), m)| ((r - l) / 2., f64::midpoint(*l, *r) - m))
            .unzip();
        Some(Self {
            frame,
            center,
            scale,
            beta,
            middle,
            linear,
            quadratic,
        })
    }

    fn shift(&self, i: usize, t: f64) -> f64 {
        self.middle.mean[i] + t * (self.linear[i] + t * self.quadratic[i])
    }

    pub(super) fn decode(&self, z: &[f64]) -> (Vec<f64>, f64) {
        let t = self.center + self.scale * z[0];
        let n = z.len() - 1;
        let mut y = z[1..].to_vec();
        solve_upper_t(&self.middle.lower, n, &mut y);
        let log_scale = 0.5 * self.beta * t;
        for (i, v) in y.iter_mut().enumerate() {
            *v = self.shift(i, t) + (-log_scale).exp() * *v;
        }
        (
            self.frame.point(t, &y),
            -0.5 * norm2(z) + log_scale * super::dimension(n),
        )
    }

    fn log_q(&self, x: &[f64]) -> f64 {
        let t = dot(x, &self.frame.u);
        let y: Vec<_> = self
            .frame
            .basis
            .iter()
            .enumerate()
            .map(|(i, b)| dot(x, b) - self.shift(i, t))
            .collect();
        let n = y.len();
        let sq: f64 = (0..n)
            .map(|j| {
                (j..n)
                    .map(|i| self.middle.lower[i * n + j] * y[i])
                    .sum::<f64>()
                    .powi(2)
            })
            .sum();
        let log_precision = self.beta * t;
        0.5 * (super::dimension(n) * log_precision
            - ((t - self.center) / self.scale).powi(2)
            - log_precision.exp() * sq)
    }

    pub(super) fn propose(&self, rng: &mut Substream) -> (Vec<f64>, f64) {
        self.decode(&super::normal(rng, self.frame.u.len()))
    }

    // A check centered at zero can miss structure beyond a displaced mode.
    fn around_center(&self, target: &impl Density, rng: &mut Substream) -> bool {
        let (center, log_q) = self.decode(&vec![0.; self.frame.u.len()]);
        let base = target.evaluate(&center, None);
        (0..16).all(|_| {
            let offset = super::normal(rng, center.len());
            [-1., 1.].into_iter().all(|sign| {
                let point: Vec<_> = center
                    .iter()
                    .zip(&offset)
                    .map(|(x, z)| x + sign * 5. * z)
                    .collect();
                let change = target.evaluate(&point, None) - base;
                let residual = change - (self.log_q(&point) - log_q);
                change.is_finite() && residual.abs() < 1e-4 + 1e-7 * change.abs()
            })
        })
    }

    pub(super) fn find(
        target: &impl Density,
        d: usize,
        rng: &mut Substream,
        guarded: bool,
    ) -> Option<Self> {
        if d < 2 {
            return None;
        }
        let base = trace_gradient(target, &vec![0.; d])?;
        let shifted = trace_gradient(target, &super::normal(rng, d))?;
        let difference = shifted.iter().zip(&base).map(|(x, y)| x - y).collect();
        let mut axes = vec![base, difference];
        for _ in 0..3 {
            if let Some(u) = exponential_axis(target, &super::normal(rng, d)) {
                axes.push(u);
            }
        }
        for axis in axes {
            if let Some(q) = Self::fit(target, axis)
                && super::wide_check(target, d, rng, |x| q.log_q(x))
                && super::check(target, rng, |r| q.propose(r), 1e-4)
                && (!guarded || q.around_center(target, rng))
            {
                return Some(q);
            }
        }
        None
    }
}

// A translated log-linear scale can hide the axis at the origin. On a
// generic line the gradient of a quadratic plus an exponential times a
// quadratic is affine + r^k (a + k b + k² c), with c parallel to the axis.
// Second differences D kill the affine term. Then (shift-r)^3 D = 0.
// Project away D0,D1 to solve for r before isolating the leading coefficient.
fn exponential_axis(target: &impl Density, direction: &[f64]) -> Option<Vec<f64>> {
    let line: Vec<_> = (0..6)
        .map(|k| {
            let x: Vec<_> = direction.iter().map(|v| (f64::from(k) - 2.5) * v).collect();
            gradient(target, &x)
        })
        .collect::<Option<_>>()?;
    let diff: Vec<Vec<_>> = line
        .windows(3)
        .map(|w| {
            (0..direction.len())
                .map(|i| w[0][i] - 2. * w[1][i] + w[2][i])
                .collect()
        })
        .collect();
    let remove = |x: &mut [f64], axis: &[f64]| {
        let coeff = dot(x, axis) / norm2(axis);
        for (v, a) in x.iter_mut().zip(axis) {
            *v -= coeff * a;
        }
    };
    let mut second = diff[1].clone();
    remove(&mut second, &diff[0]);
    let mut residual = diff[2].clone();
    for _ in 0..2 {
        remove(&mut residual, &diff[0]);
        remove(&mut residual, &second);
    }
    let denom = dot(&diff[2], &residual);
    if denom <= 1e-12 * norm2(&diff[2]) {
        return None;
    }
    let r = dot(&diff[3], &residual) / (3. * denom);
    if !r.is_finite() || r <= 0. {
        return None;
    }
    Some(
        (0..direction.len())
            .map(|i| diff[2][i] - 2. * r * diff[1][i] + r * r * diff[0][i])
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Transport, sample_transport};

    // Shifted and rotated, with non-unit marginal and residual scales.
    struct Hierarchy;
    impl Density for Hierarchy {
        fn evaluate(&self, x: &[f64], grad: Option<&mut [f64]>) -> f64 {
            let t = 0.6 * x[0] + 0.8 * x[1] - 1.7;
            let y = 0.8 * x[0] - 0.6 * x[1] + 1.;
            let w = x[2] - 2.;
            let precision = (-0.7 * t).exp();
            let ss = 2. * y * y + w * w;
            if let Some(g) = grad {
                let gt = -t / 4. - 0.7 + 0.35 * precision * ss;
                g[0] = 0.6 * gt - 1.6 * precision * y;
                g[1] = 0.8 * gt + 1.2 * precision * y;
                g[2] = -w * precision;
            }
            -t * t / 8. - 0.7 * t - 0.5 * precision * ss
        }
    }

    #[test]
    fn shifted_scale_axis_and_jacobian() {
        let q = Conditional::fit(
            &Hierarchy,
            exponential_axis(&Hierarchy, &[1., 0.6, -1.4]).unwrap(),
        )
        .unwrap();
        let mut baseline = None;
        for t in [-2., -0.25, 0., 1., 3.] {
            let (x, lp) = q.decode(&[t, -1., 0.7]);
            assert!((lp - q.log_q(&x)).abs() < 1e-9);
            let weight = Hierarchy.evaluate(&x, None) - lp;
            assert!((weight - *baseline.get_or_insert(weight)).abs() < 1e-7);
        }
        let run = sample_transport(&Hierarchy, 3, 259, 8000, 75).unwrap();
        assert_eq!(run.proposal, Transport::Conditional);
        assert_eq!(run.accepted, 259);
    }
}
