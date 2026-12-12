//! Development experiments with frozen Metropolis proposals. See docs/CASCADE-NEXT.md.
//! A finite trajectory carries no convergence or evidence claim.

mod hmc;
mod shell;
pub use shell::{ShellFit, ShellPlan, sample_shell, shell_plan};
mod transport;
pub use hmc::{Adaptation, HmcRun, sample_hmc};
#[cfg(feature = "proposal-audit")]
pub use transport::audit_radial;
pub use transport::{
    Scatter, Search, SliceSearch, Transport, TransportRun, sample_ensemble, sample_grid,
    sample_guarded, sample_local_tails, sample_mixture, sample_ranked, sample_scatter,
    sample_search, sample_slices, sample_transport, sample_uncoupled,
};

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_ir::linalg::{cholesky_f64, solve_lower, solve_upper_t};

/// An unconstrained log density, up to a constant. Write the gradient when requested.
pub trait Density {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64;

    /// Return density values and gradients in input order. Charge every row.
    fn gradients(&self, rows: &[Vec<f64>]) -> Vec<(f64, Vec<f64>)> {
        rows.iter()
            .map(|x| {
                let mut grad = vec![0.; x.len()];
                let lp = self.evaluate(x, Some(&mut grad));
                (lp, grad)
            })
            .collect()
    }

    /// Evaluate an ordered block of independent proposals. Charge each row.
    fn log_densities(&self, rows: &[Vec<f64>]) -> Vec<f64> {
        rows.iter().map(|x| self.evaluate(x, None)).collect()
    }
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
    pub refresh: bool,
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
        let mut x = vec![0.; z.len()];
        self.decode_into(z, &mut x);
        x
    }

    fn decode_into(&self, z: &[f64], x: &mut [f64]) {
        x.copy_from_slice(z);
        if let Some(l) = &self.lower {
            solve_upper_t(l, z.len(), x);
            for (v, m) in x.iter_mut().zip(&self.center) {
                *v += m;
            }
        }
    }

    // Pilot evidence of a good proposal is never permission to skip MH.
    fn probe(&self, target: &impl Density, lp: f64, seed: u64, calls: &mut usize) -> bool {
        if self.lower.is_none() {
            return false;
        }
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 1, 0);
        (0..8).all(|_| {
            let z: Vec<_> = (0..self.center.len()).map(|_| rng.normal_f64()).collect();
            let x = self.decode(&z);
            if !x.iter().all(|v| v.is_finite()) {
                return false;
            }
            *calls += 1;
            let residual = target.evaluate(&x, None) - lp + 0.5 * norm2(&z);
            residual.abs() < 1e-5
        })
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
    chain(target, dim, draw_count, budget, seed, mode, false)
}

/// Experiment 002. Freeze an independence kernel when the Gaussian pilot fits.
///
/// # Errors
/// As for [`sample`]. The budget must also cover up to eight pilot calls.
pub fn sample_refresh(
    target: &impl Density,
    dim: usize,
    draw_count: usize,
    budget: usize,
    seed: u64,
) -> Result<Trajectory, Failure> {
    chain(
        target,
        dim,
        draw_count,
        budget,
        seed,
        Coordinates::LocalQuadratic,
        true,
    )
}

fn chain(
    target: &impl Density,
    dim: usize,
    draw_count: usize,
    budget: usize,
    seed: u64,
    mode: Coordinates,
    probe: bool,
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
    let required = if fit {
        dim + 2 + 8 * usize::from(probe)
    } else {
        1
    };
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
    let refresh = probe && chart.probe(target, lp, seed, &mut calls);
    let (steps, warmup, stride) = if refresh {
        (draw_count, 0, 1)
    } else {
        (steps, WARMUP, STRIDE)
    };
    let mut draws = Vec::with_capacity(draw_count);
    let mut proposal = vec![0.; dim];
    let mut x = vec![0.; dim];
    let mut accepted = 0;
    let scale = 2.38 / f64::from(u32::try_from(dim).map_err(|_| Failure::InvalidSize)?).sqrt();
    for step in 0..steps {
        let phase = if step < warmup {
            PhaseDomain::Pilot
        } else {
            PhaseDomain::Production
        };
        let mut rng = Substream::new(seed, phase, 0, step as u64);
        let independent = refresh || rng.uniform_f64() < 0.25;
        for (next, v) in proposal.iter_mut().zip(&z) {
            let noise = rng.normal_f64();
            *next = if independent {
                noise
            } else {
                v + scale * noise
            };
        }
        chart.decode_into(&proposal, &mut x);
        if !x.iter().all(|v| v.is_finite()) {
            return Err(Failure::Numerical);
        }
        let next_lp = target.evaluate(&x, None);
        let ratio = next_lp - lp + correction(&z, &proposal, independent);
        if ratio.is_nan() || next_lp == f64::INFINITY {
            return Err(Failure::Numerical);
        }
        if rng.uniform_f64().ln() < ratio {
            std::mem::swap(&mut z, &mut proposal);
            lp = next_lp;
            accepted += 1;
        }
        if step >= warmup && (step + 1 - warmup).is_multiple_of(stride) {
            draws.push(chart.decode(&z));
        }
    }
    Ok(Trajectory {
        draws,
        evaluations: calls + steps,
        refresh,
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
    fn refresh_matches_independent_reference_on_shifted_gaussian() {
        let target = Gaussian(Cell::new(0));
        let out = sample_refresh(&target, 2, 128, 2000, 7).unwrap();
        assert!(out.refresh);
        assert_eq!(out.evaluations, 128 + 4 + 8);
        assert_eq!(target.0.get(), out.evaluations);
        for (step, draw) in out.draws.iter().enumerate() {
            let mut rng = Substream::new(7, PhaseDomain::Production, 0, step as u64);
            let u = rng.normal_f64();
            let v = rng.normal_f64();
            assert!((draw[0] - (3. + (u - v) / 2.)).abs() < 1e-9);
            assert!((draw[1] - (v - 2.)).abs() < 1e-9);
        }
    }

    #[test]
    fn reject_curved_pilot_without_changing_production_draws() {
        struct Quartic;
        impl Density for Quartic {
            fn evaluate(&self, x: &[f64], g: Option<&mut [f64]>) -> f64 {
                if let Some(g) = g {
                    g[0] = -x[0] - 4. * x[0].powi(3);
                }
                -0.5 * x[0] * x[0] - x[0].powi(4)
            }
        }
        let base = sample(&Quartic, 1, 100, 1000, 7, Coordinates::LocalQuadratic).unwrap();
        let out = sample_refresh(&Quartic, 1, 100, 1000, 7).unwrap();
        assert!(!out.refresh);
        assert!(out.evaluations > base.evaluations);
        assert_eq!(base.draws, out.draws);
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
