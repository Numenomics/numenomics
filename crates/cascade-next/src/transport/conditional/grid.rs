//! Numerical scalar marginal with Gaussian conditional proposals.
use super::super::{check, dimension, normal};
use super::{Density, Frame, Slice, Substream};
use numenomics_core::simd;

const BINS: usize = 128;

pub(in crate::transport) struct Grid {
    frame: Frame,
    start: f64,
    step: f64,
    nodes: Vec<Slice>,
    // Cumulative masses in grid units, including both infinite tails.
    cumulative: Vec<f64>,
    rates: [f64; 2],
    log_area: f64,
}

// L Lᵀ is the precision. Return the conditional log density up to the
// common normal constant. Convex interpolation preserves positive pivots.
fn fiber(
    frame: &Frame,
    t: f64,
    left: &Slice,
    right: &Slice,
    fraction: f64,
    mut z: Vec<f64>,
) -> (Vec<f64>, f64) {
    let n = z.len();
    let mix = |x: &f64, y: &f64| (1. - fraction) * x + fraction * y;
    let lower: Vec<_> = left
        .lower
        .iter()
        .zip(&right.lower)
        .map(|(x, y)| mix(x, y))
        .collect();
    let log_det: f64 = (0..n).map(|i| lower[i * (n + 1)].ln()).sum();
    let log_q = log_det - 0.5 * simd::norm_sq(&z);
    simd::solve_upper_t_in_place(&lower, n, &mut z);
    for (i, value) in z.iter_mut().enumerate() {
        *value += mix(&left.mean[i], &right.mean[i]);
    }
    (frame.point(t, &z), log_q)
}

fn gaussian_fibers(frame: &Frame, target: &impl Density, rng: &mut Substream) -> Option<()> {
    for t in [0., 1.] {
        let s = frame.slice(target, t)?;
        for scale in [1., 1., 2., 2.] {
            let mut z = normal(rng, s.mean.len());
            for v in &mut z {
                *v *= scale;
            }
            let (x, q) = fiber(frame, t, &s, &s, 0., z);
            let error = target.evaluate(&x, None) - q - s.marginal;
            if !error.is_finite() || error.abs() > 0.02 {
                return None;
            }
        }
    }
    Some(())
}

// Locate a peak, then bracket each shoulder separately so a long tail
// on one side need not double the grid width. Bound all pilot searches.
fn bounds(log_p: impl Fn(f64) -> Option<f64>) -> Option<(f64, f64)> {
    let mut center = 0.;
    let mut peak = log_p(center)?;
    let mut step = 1.;
    for _ in 0..18 {
        let left = log_p(center - step)?;
        let right = log_p(center + step)?;
        if left.max(right) > peak {
            center += if left > right { -step } else { step };
            peak = left.max(right);
            step *= 2.;
        } else {
            step *= 0.5;
        }
    }
    let edge = |sign: f64| {
        let mut radius = 1.;
        let mut inner = 0.;
        let mut outer = f64::INFINITY;
        for _ in 0..18 {
            if log_p(center + sign * radius)? < peak - 12. {
                outer = radius;
            } else {
                inner = radius;
            }
            if outer <= 1.05 * inner {
                return Some(center + sign * outer);
            }
            radius = if outer.is_finite() {
                f64::midpoint(inner, outer)
            } else {
                2. * inner
            };
        }
        None
    };
    Some((edge(-1.)?, edge(1.)?))
}

// Measure distance from the higher end of a bin. The density relative
// to this end is exp(-drop * distance), even for a steep rising bin.
fn integral(drop: f64) -> f64 {
    if drop == 0. {
        1.
    } else {
        -(-drop).exp_m1() / drop
    }
}

fn quantile(drop: f64, u: f64) -> f64 {
    if drop == 0. {
        u
    } else {
        -(u * (-drop).exp_m1()).ln_1p() / drop
    }
}

impl Grid {
    pub(in crate::transport) fn find(
        target: &impl Density,
        d: usize,
        rng: &mut Substream,
        guarded: bool,
    ) -> Option<Self> {
        if !(2..=32).contains(&d) {
            return None;
        }
        // Spend the grid budget only once.
        let frame = (0..d).find_map(|i| {
            let mut axis = vec![0.; d];
            axis[i] = 1.;
            let frame = Frame::new(axis)?;
            gaussian_fibers(&frame, target, rng)?;
            Some(frame)
        })?;
        Self::fit(frame, target, rng, guarded)
    }

    pub(in crate::transport) fn discover(
        target: &impl Density,
        d: usize,
        rng: &mut Substream,
        oblique: bool,
    ) -> Option<Self> {
        if !(2..=32).contains(&d) {
            return None;
        }
        let frame = Frame::new(super::normal::find(target, d, rng, oblique)?)?;
        gaussian_fibers(&frame, target, rng)?;
        Self::fit(frame, target, rng, true)
    }

    fn fit(
        frame: Frame,
        target: &impl Density,
        rng: &mut Substream,
        guarded: bool,
    ) -> Option<Self> {
        let (start, end) = bounds(|t| Some(frame.slice(target, t)?.marginal))?;
        let step = (end - start) / dimension(BINS);
        let mut nodes = (0..=BINS)
            .map(|i| frame.slice(target, start + step * dimension(i)))
            .collect::<Option<Vec<_>>>()?;
        let peak = nodes
            .iter()
            .map(|s| s.marginal)
            .fold(f64::NEG_INFINITY, f64::max);
        if guarded {
            let mode = nodes
                .iter()
                .position(|v| v.marginal.total_cmp(&peak).is_eq())?;
            for index in [mode / 2, mode, usize::midpoint(mode, BINS)] {
                let t = start + step * dimension(index);
                let node = &nodes[index];
                for _ in 0..12 {
                    let mut z = normal(rng, frame.fiber_dim());
                    for v in &mut z {
                        *v *= 5.;
                    }
                    for _ in 0..2 {
                        let (point, log_q) = fiber(&frame, t, node, node, 0., z.clone());
                        let error = target.evaluate(&point, None) - log_q - node.marginal;
                        if !error.is_finite() || error.abs() > 0.05 {
                            return None;
                        }
                        for v in &mut z {
                            *v = -*v;
                        }
                    }
                }
            }
        }
        for s in &mut nodes {
            s.marginal -= peak;
        }

        // Continue the outer secants, freezing the Gaussian at each edge.
        let rates = [
            nodes[1].marginal - nodes[0].marginal,
            nodes[BINS - 1].marginal - nodes[BINS].marginal,
        ];
        if rates.iter().any(|r| !r.is_finite() || *r <= 0.) {
            return None;
        }
        let mut total = nodes[0].marginal.exp() / rates[0];
        let mut cumulative = vec![total];
        for pair in nodes.windows(2) {
            let a = pair[0].marginal;
            let b = pair[1].marginal;
            total += a.max(b).exp() * integral((a - b).abs());
            cumulative.push(total);
        }
        total += nodes[BINS].marginal.exp() / rates[1];
        cumulative.push(total);
        let log_area = (step * total).ln();
        // Reject if roundoff would make any interval unreachable.
        if !log_area.is_finite()
            || cumulative[0] <= 0.
            || cumulative.windows(2).any(|w| w[1] <= w[0])
        {
            return None;
        }
        let grid = Self {
            frame,
            start,
            step,
            nodes,
            cumulative,
            rates,
            log_area,
        };
        for _ in 0..4 {
            if !check(target, rng, |r| grid.propose(r), 0.1) {
                return None;
            }
        }
        Some(grid)
    }

    pub(in crate::transport) fn propose(&self, rng: &mut Substream) -> (Vec<f64>, f64) {
        self.draw(
            rng.uniform_f64(),
            rng.uniform_f64(),
            normal(rng, self.frame.fiber_dim()),
        )
    }

    pub(in crate::transport) fn draw(
        &self,
        choice: f64,
        uniform: f64,
        z: Vec<f64>,
    ) -> (Vec<f64>, f64) {
        let mass = choice * self.cumulative[BINS + 1];
        let bin = self.cumulative.partition_point(|&v| v < mass);
        let ((x, conditional), marginal) = if bin == 0 || bin > BINS {
            let side = usize::from(bin > BINS);
            let i = side * BINS;
            let s = &self.nodes[i];
            let log_ratio = uniform.ln();
            let offset = log_ratio / self.rates[side];
            let t =
                self.start + self.step * (dimension(i) + if side == 0 { offset } else { -offset });
            (fiber(&self.frame, t, s, s, 0., z), s.marginal + log_ratio)
        } else {
            let left = &self.nodes[bin - 1];
            let right = &self.nodes[bin];
            let delta = right.marginal - left.marginal;
            let distance = quantile(delta.abs(), uniform);
            let fraction = if delta > 0. { 1. - distance } else { distance };
            let t = self.start + self.step * (dimension(bin - 1) + fraction);
            (
                fiber(&self.frame, t, left, right, fraction, z),
                (1. - fraction) * left.marginal + fraction * right.marginal,
            )
        };
        (
            x,
            marginal - self.log_area + conditional
                - 0.5 * dimension(self.frame.fiber_dim()) * std::f64::consts::TAU.ln(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolated_precision_and_shift() {
        let frame = Frame::new(vec![1., 0.]).unwrap();
        let node = |l: f64, m| Slice {
            lower: vec![l],
            mean: vec![m],
            log_det: l.ln(),
            marginal: 0.,
        };
        // At one quarter the mean is -1 and the precision is 4.
        let (x, q) = fiber(&frame, 0.25, &node(1., -2.), &node(5., 2.), 0.25, vec![3.]);
        assert!((x[1] - 0.5).abs() < 1e-12);
        assert!((q - (2_f64.ln() - 4.5)).abs() < 1e-12);
    }

    #[test]
    fn truncated_exponential_inverse() {
        for drop in [0., 1e-12, 0.5, 10., 1000.] {
            for u in [0.01, 0.25, 0.9] {
                let x = quantile(drop, u);
                let mass = x * integral(drop * x);
                assert!((mass / integral(drop) - u).abs() < 1e-12);
            }
        }
    }
}
