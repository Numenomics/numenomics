//! An additional mode search in local precision coordinates.
use super::{Density, Mode, Radial, Substream, Tails, ascend, norm2};
use crate::transport::{dimension, normal};
use numenomics_ir::linalg::solve_lower;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Search {
    Guided,
    Random,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn unit(mut x: Vec<f64>) -> Option<Vec<f64>> {
    let n = norm2(&x).sqrt();
    if !n.is_finite() || n <= f64::EPSILON {
        return None;
    }
    for v in &mut x {
        *v /= n;
    }
    Some(x)
}

struct Plane {
    radial: Vec<f64>,
    tangent: Vec<f64>,
    weight: f64,
}

impl Plane {
    fn new(radial: Vec<f64>, mut grad: Vec<f64>, radius: f64) -> Option<Self> {
        // Removing the radial component cancels any radial log-density fit.
        let projection = dot(&grad, &radial);
        for (v, u) in grad.iter_mut().zip(&radial) {
            *v -= projection * u;
        }
        let strength = radius * norm2(&grad).sqrt();
        if !strength.is_finite() || strength < 1e-7 {
            return None;
        }
        Some(Self {
            radial,
            tangent: unit(grad)?,
            weight: strength.min(0.01),
        })
    }
}

// For common spherical profiles around two centers, every informative
// plane contains the displacement. Iterate the weighted mean projector.
fn direction(planes: &[Plane], d: usize) -> Option<Vec<f64>> {
    let mut axis = vec![0.; d];
    for p in planes {
        for (x, t) in axis.iter_mut().zip(&p.tangent) {
            *x += p.weight * t;
        }
    }
    for _ in 0..12 {
        let v = unit(axis)?;
        axis = vec![0.; d];
        for p in planes {
            let a = p.weight * dot(&p.radial, &v);
            let b = p.weight * dot(&p.tangent, &v);
            for ((x, r), t) in axis.iter_mut().zip(&p.radial).zip(&p.tangent) {
                *x += a * r + b * t;
            }
        }
    }
    unit(axis)
}

impl Radial {
    fn search_axis(
        &self,
        target: &impl Density,
        rng: &mut Substream,
        search: Search,
    ) -> Option<Vec<f64>> {
        let mode = &self.modes[0];
        let d = mode.center.len();
        let mut planes = Vec::new();
        for scale in [1., 2., 4., 8., 16., 32.] {
            let radius = scale * dimension(d).sqrt();
            for _ in 0..16 {
                let u = unit(normal(rng, d))?;
                let x = mode.decode(u.iter().map(|v| radius * v).collect());
                let mut gradient = vec![0.; d];
                if !target.evaluate(&x, Some(&mut gradient)).is_finite() {
                    continue;
                }
                // x = m + L^{-T} z, so the gradient in z is L^{-1} g.
                solve_lower(&mode.lower, d, &mut gradient);
                if let Some(p) = Plane::new(u, gradient, radius) {
                    planes.push(p);
                }
            }
        }
        let axis = direction(&planes, d)?;
        // Both arms consume the same random numbers and use the same trigger.
        let random = unit(normal(rng, d))?;
        Some(match search {
            Search::Guided => axis,
            Search::Random => random,
        })
    }

    pub(in crate::transport) fn expand(
        &self,
        target: &impl Density,
        rng: &mut Substream,
        search: Search,
    ) -> Option<Self> {
        let [first] = self.modes.as_slice() else {
            return None;
        };
        let d = first.center.len();
        if !(2..=128).contains(&d) {
            return None;
        }
        let axis = self.search_axis(target, rng, search)?;
        let base = target.evaluate(&first.center, None);
        if !base.is_finite() {
            return None;
        }
        let mut modes = Vec::new();
        let mut remaining = 144;
        for sign in [-1., 1.] {
            // Search along both half-lines for the largest log residual,
            // then release the optimizer from the line.
            let mut best = f64::NEG_INFINITY;
            let mut start = None;
            for step in 0..=28 {
                let radius = sign * dimension(d).sqrt() * 2_f64.powf(f64::from(step) / 4. - 1.);
                let x = first.decode(axis.iter().map(|v| radius * v).collect());
                let residual = target.evaluate(&x, None) - base - self.log_q(&x);
                if residual.is_finite() && residual > best {
                    start = Some(x);
                    best = residual;
                }
            }
            let Some((lp, x)) = start.and_then(|x| ascend(target, x, &mut remaining)) else {
                continue;
            };
            if first.radius2(&x) < 1. || modes.iter().any(|m: &Mode| m.radius2(&x) < 1e-6) {
                continue;
            }
            if let Some(mode) = Mode::fit(target, x, lp - base) {
                modes.push(mode);
            }
        }
        if modes.is_empty() {
            return None;
        }
        modes.push(Mode::fit(target, first.center.clone(), 0.)?);
        Self::from_modes(target, modes, rng, Tails::Local)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhaseDomain;

    #[test]
    fn planes_recover_axis_despite_radial_contamination() {
        let delta = unit(vec![1., -3., 2., 0.5]).unwrap();
        let mut rng = Substream::new(548, PhaseDomain::Pilot, 6, 0);
        let planes: Vec<_> = (0..96)
            .map(|_| {
                let u = unit(normal(&mut rng, 4)).unwrap();
                let slope = 100. * rng.normal_f64();
                let g = u
                    .iter()
                    .zip(&delta)
                    .map(|(v, t)| slope * v + 0.03 * t)
                    .collect();
                Plane::new(u, g, 8.).unwrap()
            })
            .collect();
        let axis = direction(&planes, 4).unwrap();
        assert!(dot(&axis, &delta) > 1. - 1e-10);
        assert!(Plane::new(vec![1., 0.], vec![-3., 0.], 4.).is_none());
        assert!(direction(&[], 4).is_none());
    }
}
