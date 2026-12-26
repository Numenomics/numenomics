//! A polynomial conditional mean and log-linear conditional precision.
pub(super) mod grid;
mod normal;
use super::{Density, Substream};
use numenomics_core::simd;

fn dot(x: &[f64], y: &[f64]) -> f64 {
    simd::dot(x, y)
}

fn norm2(x: &[f64]) -> f64 {
    simd::norm_sq(x)
}

fn transpose_lower(lower: &[f64], n: usize) -> Vec<f64> {
    let mut upper = vec![0.0; n * n];
    for i in 0..n {
        let row = &lower[i * n..=i * n + i];
        for (j, &v) in row.iter().enumerate() {
            upper[j * n + i] = v;
        }
    }
    upper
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

/// Implicit Householder frame: stores unit axis `u` and compact reflection `(v, factor)`
/// so trailing-column forward action `B y` and transpose projection `B^T g` run in `O(d)`
/// without materializing the `(d - 1) x d` basis matrix.
struct Frame {
    u: Vec<f64>,
    v: Vec<f64>,
    factor: f64,
}

impl Frame {
    fn new(mut u: Vec<f64>) -> Option<Self> {
        if u.is_empty() {
            return None;
        }
        let n = simd::norm_sq(&u).sqrt();
        if !n.is_finite() || n < 1e-10 {
            return None;
        }
        let inv_n = 1.0 / n;
        for x in &mut u {
            *x *= inv_n;
        }
        // Choose the non-cancelling Householder sign so ||v||^2 = 2(1 + |u[0]|) >= 2.
        let mut v = u.clone();
        v[0] += v[0].signum();
        let factor = 2.0 / simd::norm_sq(&v);
        Some(Self { u, v, factor })
    }

    fn fiber_dim(&self) -> usize {
        self.u.len().saturating_sub(1)
    }

    fn point(&self, t: f64, y: &[f64]) -> Vec<f64> {
        let dim = self.u.len();
        let len = y.len();
        let mut out = vec![0.0; dim];
        if len == 0 {
            for (dst, &ui) in out.iter_mut().zip(&self.u) {
                *dst = t * ui;
            }
            return out;
        }
        let alpha = self.factor * simd::dot(&self.v[1..=len], y);
        out[0] = t * self.u[0] - alpha * self.v[0];
        for (((dst, &ui), &vi), &yi) in out[1..=len]
            .iter_mut()
            .zip(&self.u[1..=len])
            .zip(&self.v[1..=len])
            .zip(y)
        {
            *dst = t * ui - alpha * vi + yi;
        }
        for ((dst, &ui), &vi) in out[len + 1..]
            .iter_mut()
            .zip(&self.u[len + 1..])
            .zip(&self.v[len + 1..])
        {
            *dst = t * ui - alpha * vi;
        }
        out
    }

    fn project(&self, grad: &[f64], out: &mut [f64]) {
        let alpha = self.factor * simd::dot(&self.v, grad);
        for ((dst, &gi), &vi) in out.iter_mut().zip(&grad[1..]).zip(&self.v[1..]) {
            *dst = gi - alpha * vi;
        }
    }

    fn slice(&self, target: &impl Density, t: f64) -> Option<Slice> {
        let dim = self.u.len();
        let fiber = self.fiber_dim();
        let center = self.point(t, &[]);
        let mut grad = vec![0.0; dim];
        if !target.evaluate(&center, Some(&mut grad)).is_finite() || !simd::all_finite(&grad) {
            return None;
        }
        let mut mean = vec![0.0; fiber];
        self.project(&grad, &mut mean);
        let mut lower = vec![0.0; fiber * fiber];
        let mut probe = vec![0.0; dim];
        for i in 0..fiber {
            let vi1 = self.v[i + 1];
            let row = &mut lower[i * fiber..=i * fiber + i];
            for step_h in [-1.0, 1.0] {
                let scale = -step_h * self.factor * vi1;
                for ((dst, &c), &vr) in probe.iter_mut().zip(&center).zip(&self.v) {
                    *dst = c + scale * vr;
                }
                probe[i + 1] += step_h;
                if !target.evaluate(&probe, Some(&mut grad)).is_finite() || !simd::all_finite(&grad)
                {
                    return None;
                }
                let alpha = self.factor * simd::dot(&self.v, &grad);
                let coeff = -0.5 * step_h;
                for ((dst, &gj), &vj) in
                    row.iter_mut().zip(&grad[1..=i + 1]).zip(&self.v[1..=i + 1])
                {
                    *dst += coeff * (gj - alpha * vj);
                }
            }
        }
        simd::cholesky_in_place(&mut lower, fiber).ok()?;
        let log_det: f64 = (0..fiber).map(|i| lower[i * (fiber + 1)].ln()).sum();
        simd::solve_lower_in_place(&lower, fiber, &mut mean);
        simd::solve_upper_t_in_place(&lower, fiber, &mut mean);
        if !simd::all_finite(&mean) {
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
    middle_upper_t: Vec<f64>,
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
        let n = frame.fiber_dim();
        let beta = (right.log_det - left.log_det) / f64::from(u32::try_from(n).ok()?);
        let (linear, quadratic) = left
            .mean
            .iter()
            .zip(&right.mean)
            .zip(&middle.mean)
            .map(|((l, r), m)| ((r - l) / 2., f64::midpoint(*l, *r) - m))
            .unzip();
        let middle_upper_t = transpose_lower(&middle.lower, n);
        Some(Self {
            frame,
            center,
            scale,
            beta,
            middle,
            middle_upper_t,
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
        simd::solve_upper_t_in_place(&self.middle.lower, n, &mut y);
        let log_scale = 0.5 * self.beta * t;
        let scale = (-log_scale).exp();
        for (i, v) in y.iter_mut().enumerate() {
            *v = self.shift(i, t) + scale * *v;
        }
        (
            self.frame.point(t, &y),
            -0.5 * simd::norm_sq(z) + log_scale * super::dimension(n),
        )
    }

    fn log_q(&self, x: &[f64]) -> f64 {
        let t = simd::dot(x, &self.frame.u);
        let n = self.frame.fiber_dim();
        let alpha = self.frame.factor * simd::dot(&self.frame.v, x);
        let mut y_stack = [0.0; 128];
        let mut y_heap = Vec::new();
        let y: &mut [f64] = if n <= y_stack.len() {
            &mut y_stack[..n]
        } else {
            y_heap.resize(n, 0.0);
            &mut y_heap
        };
        for (i, dst) in y.iter_mut().enumerate() {
            *dst = (x[i + 1] - alpha * self.frame.v[i + 1]) - self.shift(i, t);
        }
        let sq = simd::upper_tri_matvec_norm_sq(&self.middle_upper_t, n, y);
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

    struct CorrelatedQuad;
    impl Density for CorrelatedQuad {
        fn evaluate(&self, x: &[f64], mut grad: Option<&mut [f64]>) -> f64 {
            let dim = x.len();
            let mut lp = 0.0;
            for i in 0..dim {
                let diag = 1.0 + 0.05 * f64::from(u32::try_from(i).unwrap());
                let mut hxi = diag * (x[i] - 0.1);
                if i > 0 {
                    hxi += 0.15 * (x[i - 1] - 0.1);
                }
                if i + 1 < dim {
                    hxi += 0.15 * (x[i + 1] - 0.1);
                }
                if let Some(ref mut g) = grad {
                    g[i] = -hxi;
                }
                lp -= 0.5 * (x[i] - 0.1) * hxi;
            }
            lp
        }
    }

    fn dense_householder_basis(u_in: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let norm = u_in.iter().map(|v| v * v).sum::<f64>().sqrt();
        let unit: Vec<f64> = u_in.iter().map(|v| v / norm).collect();
        let mut hv = unit.clone();
        hv[0] += hv[0].signum();
        let factor = 2.0 / hv.iter().map(|x| x * x).sum::<f64>();
        let basis = (1..unit.len())
            .map(|i| {
                let mut col: Vec<_> = hv.iter().map(|x| -factor * hv[i] * x).collect();
                col[i] += 1.0;
                col
            })
            .collect();
        (unit, basis)
    }

    fn assert_frame_axis_parity(axis: &[f64], rng: &mut Substream) {
        use numenomics_ir::linalg::{cholesky_f64, solve_lower, solve_upper_t};

        let dim = axis.len();
        let fiber = dim - 1;
        let frame = Frame::new(axis.to_vec()).unwrap();
        assert!(frame.factor.is_finite() && frame.factor > 0.0);
        let (u_ref, basis_ref) = dense_householder_basis(axis);

        let cols: Vec<Vec<f64>> = (0..fiber)
            .map(|j| {
                let mut ej = vec![0.0; fiber];
                ej[j] = 1.0;
                frame.point(0.0, &ej)
            })
            .collect();
        for (j, col_j) in cols.iter().enumerate() {
            assert!(dot(&u_ref, col_j).abs() < 1e-13);
            for (k, col_k) in cols.iter().enumerate() {
                let expected = if j == k { 1.0 } else { 0.0 };
                assert!((dot(col_j, col_k) - expected).abs() < 1e-13);
            }
            for (got_v, ref_v) in col_j.iter().zip(&basis_ref[j]) {
                assert!((got_v - ref_v).abs() < 1e-13);
            }
        }

        let coords: Vec<f64> = (0..fiber).map(|_| rng.normal_f64()).collect();
        let slice_t = 0.73;
        let got_pt = frame.point(slice_t, &coords);
        let mut ref_pt: Vec<f64> = u_ref.iter().map(|v| slice_t * v).collect();
        for (coeff, col) in coords.iter().zip(&basis_ref) {
            for (dst, val) in ref_pt.iter_mut().zip(col) {
                *dst += coeff * val;
            }
        }
        for (got_v, ref_v) in got_pt.iter().zip(&ref_pt) {
            assert!((got_v - ref_v).abs() < 1e-12);
        }

        if dim >= 2 {
            let got_slice = frame.slice(&CorrelatedQuad, slice_t).unwrap();
            let center: Vec<f64> = u_ref.iter().map(|v| slice_t * v).collect();
            let g0 = gradient(&CorrelatedQuad, &center).unwrap();
            let mut ref_mean: Vec<f64> = basis_ref.iter().map(|col| dot(col, &g0)).collect();
            let mut ref_lower = vec![0.0; fiber * fiber];
            for (i, col_i) in basis_ref.iter().enumerate() {
                for step_h in [-1.0, 1.0] {
                    let pt: Vec<f64> = center
                        .iter()
                        .zip(col_i)
                        .map(|(v, w)| v + step_h * w)
                        .collect();
                    let grad = gradient(&CorrelatedQuad, &pt).unwrap();
                    for (j, col_j) in basis_ref.iter().enumerate().take(i + 1) {
                        ref_lower[i * fiber + j] -= step_h * 0.5 * dot(col_j, &grad);
                    }
                }
            }
            cholesky_f64(&mut ref_lower, fiber).unwrap();
            let ref_log_det: f64 = (0..fiber).map(|i| ref_lower[i * (fiber + 1)].ln()).sum();
            solve_lower(&ref_lower, fiber, &mut ref_mean);
            solve_upper_t(&ref_lower, fiber, &mut ref_mean);
            assert!((got_slice.log_det - ref_log_det).abs() < 1e-12);
            for (got_v, ref_v) in got_slice.mean.iter().zip(&ref_mean) {
                assert!((got_v - ref_v).abs() < 1e-12);
            }
            for (got_v, ref_v) in got_slice.lower.iter().zip(&ref_lower) {
                assert!((got_v - ref_v).abs() < 1e-12);
            }

            let cond = Conditional::fit(&CorrelatedQuad, axis.to_vec()).unwrap();
            let probe: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
            let got_lq = cond.log_q(&probe);
            let t_p = dot(&probe, &u_ref);
            let y_ref: Vec<f64> = basis_ref
                .iter()
                .enumerate()
                .map(|(i, col)| dot(&probe, col) - cond.shift(i, t_p))
                .collect();
            let sq_ref: f64 = (0..fiber)
                .map(|j| {
                    (j..fiber)
                        .map(|i| cond.middle.lower[i * fiber + j] * y_ref[i])
                        .sum::<f64>()
                        .powi(2)
                })
                .sum();
            let lp_ref = cond.beta * t_p;
            let ref_lq = 0.5
                * (crate::transport::dimension(fiber) * lp_ref
                    - ((t_p - cond.center) / cond.scale).powi(2)
                    - lp_ref.exp() * sq_ref);
            assert!((got_lq - ref_lq).abs() < 1e-12);
        }
    }

    #[test]
    fn win27_householder_frame_parity_and_edge_cases() {
        use numenomics_core::rng::PhaseDomain;

        for &dim in &[1_usize, 2, 3, 17, 64] {
            let mut axes: Vec<Vec<f64>> = Vec::new();
            let mut pos_e0 = vec![0.0; dim];
            pos_e0[0] = 1.0;
            axes.push(pos_e0);
            let mut neg_e0 = vec![0.0; dim];
            neg_e0[0] = -1.0;
            axes.push(neg_e0);
            if dim > 1 {
                let mut last_e = vec![0.0; dim];
                last_e[dim - 1] = 1.0;
                axes.push(last_e);
            }
            let mut rng = Substream::new(27, PhaseDomain::Pilot, 11, dim as u64);
            axes.push((0..dim).map(|_| rng.normal_f64()).collect());
            for axis in &axes {
                assert_frame_axis_parity(axis, &mut rng);
            }
        }
    }
}
