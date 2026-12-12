//! Development experiment 001. Compare identical Metropolis kernels with and
//! without a local quadratic change of coordinates. See docs/CASCADE-NEXT.md.
//! A finite trajectory carries no convergence or evidence claim.

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_ir::linalg::{cholesky_f64, solve_lower, solve_upper_t};

/// An unconstrained log density, up to a constant. Write the gradient when requested.
pub trait Density {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinates {
    Identity,
    LocalQuadratic,
}

#[derive(Debug)]
pub struct Trajectory {
    pub draws: Vec<Vec<f64>>,
    pub evaluations: usize,
    pub accepted: usize,
    pub coordinates: Coordinates,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Failure {
    InvalidSize,
    Budget,
    InvalidOrigin,
    Numerical,
}

struct Chart {
    center: Vec<f64>,
    lower: Option<Vec<f64>>,
}

impl Chart {
    // At 0, fit g(x) ≈ g(0) - Hx. With H = LLᵀ, x = H⁻¹g(0) + L⁻ᵀz.
    fn fit(target: &impl Density, d: usize, mut g: Vec<f64>) -> Option<Self> {
        const STEP: f64 = 1e-3;
        let mut h = vec![0.; d * d];
        let mut x = vec![0.; d];
        for j in 0..d {
            x[j] = STEP;
            let col = &mut h[j * d..(j + 1) * d];
            if !target.evaluate(&x, Some(col)).is_finite() {
                col.fill(f64::NAN);
            }
            x[j] = 0.;
            for (v, base) in col.iter_mut().zip(&g) {
                *v = (base - *v) / STEP;
            }
        }
        for i in 0..d {
            for j in 0..i {
                h[i * d + j] = f64::midpoint(h[i * d + j], h[j * d + i]);
            }
        }
        cholesky_f64(&mut h, d).ok()?;
        solve_lower(&h, d, &mut g);
        solve_upper_t(&h, d, &mut g);
        g.iter().all(|v| v.is_finite()).then_some(Self {
            center: g,
            lower: Some(h),
        })
    }

    fn decode(&self, z: &[f64]) -> Vec<f64> {
        let mut x = z.to_vec();
        if let Some(l) = &self.lower {
            solve_upper_t(l, z.len(), &mut x);
            for (v, m) in x.iter_mut().zip(&self.center) {
                *v += m;
            }
        }
        x
    }
}

fn norm2(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

fn correction(from: &[f64], to: &[f64], independent: bool) -> f64 {
    if independent {
        0.5 * (norm2(to) - norm2(from))
    } else {
        0.
    }
}

/// Run one fixed-length development chain from the fitted center or the origin.
/// Includes all fit calls in the evaluation count. No adaptation during the chain.
///
/// # Errors
/// Returns an error on insufficient budget, unsupported size or invalid density.
pub fn sample(
    target: &impl Density,
    dim: usize,
    draw_count: usize,
    budget: usize,
    seed: u64,
    mode: Coordinates,
) -> Result<Trajectory, Failure> {
    const WARMUP: usize = 256;
    const STRIDE: usize = 4;
    if !(1..=1024).contains(&dim) || draw_count == 0 {
        return Err(Failure::InvalidSize);
    }
    let fit = mode == Coordinates::LocalQuadratic;
    let steps = draw_count
        .checked_mul(STRIDE)
        .and_then(|v| v.checked_add(WARMUP))
        .ok_or(Failure::Budget)?;
    let required = if fit { dim + 2 } else { 1 };
    if steps > budget.saturating_sub(required) {
        return Err(Failure::Budget);
    }

    let mut z = vec![0.; dim];
    let mut g = vec![0.; dim];
    let origin = target.evaluate(&z, fit.then_some(&mut g[..]));
    if !origin.is_finite() {
        return Err(Failure::InvalidOrigin);
    }
    let mut calls = 1;
    let mut chart = Chart {
        center: Vec::new(),
        lower: None,
    };
    let mut lp = origin;
    if fit {
        calls += dim;
        if let Some(candidate) = Chart::fit(target, dim, g) {
            calls += 1;
            let center_lp = target.evaluate(&candidate.center, None);
            if center_lp.is_finite() {
                chart = candidate;
                lp = center_lp;
            }
        }
    }
    let mut draws = Vec::with_capacity(draw_count);
    let mut accepted = 0;
    let scale = 2.38 / f64::from(u32::try_from(dim).map_err(|_| Failure::InvalidSize)?).sqrt();
    for step in 0..steps {
        let phase = if step < WARMUP {
            PhaseDomain::Pilot
        } else {
            PhaseDomain::Production
        };
        let mut rng = Substream::new(seed, phase, 0, step as u64);
        let independent = rng.uniform_f64() < 0.25;
        let proposal: Vec<_> = z
            .iter()
            .map(|v| {
                let noise = rng.normal_f64();
                if independent {
                    noise
                } else {
                    v + scale * noise
                }
            })
            .collect();
        let x = chart.decode(&proposal);
        if !x.iter().all(|v| v.is_finite()) {
            return Err(Failure::Numerical);
        }
        let next_lp = target.evaluate(&x, None);
        let ratio = next_lp - lp + correction(&z, &proposal, independent);
        if ratio.is_nan() || next_lp == f64::INFINITY {
            return Err(Failure::Numerical);
        }
        if rng.uniform_f64().ln() < ratio {
            z = proposal;
            lp = next_lp;
            accepted += 1;
        }
        if step >= WARMUP && (step + 1 - WARMUP).is_multiple_of(STRIDE) {
            draws.push(chart.decode(&z));
        }
    }
    Ok(Trajectory {
        draws,
        evaluations: calls + steps,
        accepted,
        coordinates: if chart.lower.is_some() {
            mode
        } else {
            Coordinates::Identity
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct Gaussian(Cell<usize>);
    impl Density for Gaussian {
        fn evaluate(&self, x: &[f64], g: Option<&mut [f64]>) -> f64 {
            self.0.set(self.0.get() + 1);
            let (a, b) = (x[0] - 3., x[1] + 2.);
            if let Some(g) = g {
                g.copy_from_slice(&[-4. * a - 2. * b, -2. * a - 2. * b]);
            }
            -0.5 * ((2. * a + b).powi(2) + b * b)
        }
    }

    #[test]
    fn shifted_correlated_gaussian_reduces_to_standard_normal() {
        let target = Gaussian(Cell::new(0));
        let mut g = vec![0.; 2];
        target.evaluate(&[0., 0.], Some(&mut g));
        let chart = Chart::fit(&target, 2, g).unwrap();
        for z in [[0., 0.], [1., -2.], [-4., 0.8]] {
            let lp = target.evaluate(&chart.decode(&z), None);
            assert!((lp + correction(&[0., 0.], &z, true)).abs() < 1e-9);
        }
    }

    #[test]
    fn charges_the_pilot_and_returns_original_coordinates() {
        let target = Gaussian(Cell::new(0));
        let run = sample(&target, 2, 4000, 20000, 42, Coordinates::LocalQuadratic).unwrap();
        assert_eq!(run.evaluations, target.0.get());
        assert_eq!(run.coordinates, Coordinates::LocalQuadratic);
        assert_eq!(run.draws.len(), 4000);
        let mean = run.draws.iter().map(|x| x[0]).sum::<f64>() / 4000.;
        assert!((mean - 3.).abs() < 0.1);
        assert_eq!(
            sample(
                &target,
                2,
                4000,
                run.evaluations - 1,
                42,
                Coordinates::LocalQuadratic
            )
            .unwrap_err(),
            Failure::Budget
        );
        assert_eq!(target.0.get(), run.evaluations);
    }

    #[test]
    fn nonpositive_curvature_falls_back_without_changing_random_stream() {
        struct DoubleWell;
        impl Density for DoubleWell {
            fn evaluate(&self, x: &[f64], g: Option<&mut [f64]>) -> f64 {
                let v = x[0] * x[0] - 1.;
                if let Some(g) = g {
                    g[0] = -4. * x[0] * v;
                }
                -v * v
            }
        }
        let fitted = sample(&DoubleWell, 1, 100, 1000, 42, Coordinates::LocalQuadratic).unwrap();
        let plain = sample(&DoubleWell, 1, 100, 1000, 42, Coordinates::Identity).unwrap();
        assert_eq!(fitted.coordinates, Coordinates::Identity);
        assert_eq!(fitted.draws, plain.draws);
        assert_eq!(fitted.evaluations, plain.evaluations + 1);
    }
}
