//! Standalone, batched Euclidean HMC for the fallback study. All tuning
//! ends before sampling. The broker still charges each gradient separately.
use super::shell::chart::Chart;
use super::{Density, Failure, PhaseDomain, Substream, norm2};
use numenomics_ir::linalg::cholesky_f64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Adaptation {
    Pooled,
    Separate,
    Four,
    Linear,
    Warp,
}

#[derive(Debug)]
pub struct HmcRun {
    /// Time-major order, with one consecutive row per chain.
    pub draws: Vec<Vec<f64>>,
    pub evaluations: usize,
    pub accepted: usize,
}

#[derive(Clone)]
struct State {
    x: Vec<f64>,
    grad: Vec<f64>,
    lp: f64,
}

struct Metric {
    lower: Vec<f64>,
    log_step: f64,
    history: Vec<Vec<f64>>,
    updates: u32,
}

fn number(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("bounded problem size"))
}

impl Metric {
    fn new(dim: usize) -> Self {
        let mut lower = vec![0.; dim * dim];
        for i in 0..dim {
            lower[i * dim + i] = 1.;
        }
        Self {
            lower,
            log_step: 0.01_f64.ln(),
            history: Vec::new(),
            updates: 0,
        }
    }

    fn tune(&mut self, probability: f64) {
        self.updates += 1;
        let rate = 1. / (1. + f64::from(self.updates) / 12.).sqrt();
        self.log_step = (self.log_step + rate * (probability - 0.82)).clamp(-16., 0.5);
    }

    fn refit(&mut self, dim: usize) -> Result<(), Failure> {
        let n = number(self.history.len());
        let mut mean = vec![0.; dim];
        for x in &self.history {
            for (m, v) in mean.iter_mut().zip(x) {
                *m += v / n;
            }
        }
        let mut cov = vec![0.; dim * dim];
        for x in self.history.drain(..) {
            for i in 0..dim {
                for j in 0..=i {
                    cov[i * dim + j] += (x[i] - mean[i]) * (x[j] - mean[j]) / (n - 1.);
                }
            }
        }
        // Shrink correlations and add a small identity ridge.
        let shrink = n / (n + number(dim));
        for i in 0..dim {
            for j in 0..i {
                cov[i * dim + j] *= shrink;
                cov[j * dim + i] = cov[i * dim + j];
            }
            cov[i * dim + i] += 1e-6;
        }
        cholesky_f64(&mut cov, dim).map_err(|_| Failure::Numerical)?;
        self.lower = cov;
        self.log_step = 0.2_f64.ln();
        self.updates = 0;
        Ok(())
    }

    // Work in q = L^{-1} x and p ~ N(0,I). The stored position is x.
    fn kick(&self, p: &mut [f64], grad: &[f64]) {
        let d = p.len();
        let half = 0.5 * self.log_step.exp();
        for (j, v) in p.iter_mut().enumerate() {
            *v += half * (j..d).map(|i| self.lower[i * d + j] * grad[i]).sum::<f64>();
        }
    }

    fn drift(&self, x: &mut [f64], p: &[f64]) -> bool {
        let d = x.len();
        let step = self.log_step.exp();
        for (i, dst) in x.iter_mut().enumerate() {
            let dx = step * (0..=i).map(|j| self.lower[i * d + j] * p[j]).sum::<f64>();
            // A reversed drift has the same absolute displacement. Reject
            // the entire path if a single drift exceeds the numerical guard.
            if !dx.is_finite() || dx.abs() > 16. {
                return false;
            }
            *dst += dx;
            if !dst.is_finite() {
                return false;
            }
        }
        true
    }
}

fn batch(target: &impl Density, rows: &[Vec<f64>]) -> Result<Vec<(f64, Vec<f64>)>, Failure> {
    let values = target.gradients(rows);
    if values.len() != rows.len()
        || values
            .iter()
            .zip(rows)
            .any(|((_, g), x)| g.len() != x.len())
    {
        return Err(Failure::Numerical);
    }
    Ok(values)
}

// Retain the oracle batch size even when a proposed transformation overflows.
// An invalid point receives a dummy charged evaluation and kills its trajectory.
fn latent_batch(
    target: &impl Density,
    chart: Option<&Chart>,
    rows: &[Vec<f64>],
) -> Result<Vec<(f64, Vec<f64>)>, Failure> {
    let Some(map) = chart else {
        return batch(target, rows);
    };
    let mut physical: Vec<_> = rows.iter().map(|z| map.physical(z)).collect();
    let mut invalid = Vec::new();
    for (i, x) in physical.iter_mut().enumerate() {
        if !x.iter().all(|v| v.is_finite()) {
            x.fill(0.);
            invalid.push(i);
        }
    }
    let mut values = batch(target, &physical)?;
    for (z, (lp, grad)) in rows.iter().zip(&mut values) {
        map.pull(z, lp, grad);
    }
    for i in invalid {
        values[i].0 = f64::NEG_INFINITY;
    }
    Ok(values)
}

fn step(
    target: &impl Density,
    chart: Option<&Chart>,
    states: &mut [State],
    metrics: &[Metric],
    length: usize,
    rng: &mut Substream,
) -> Result<(Vec<f64>, usize), Failure> {
    let n = states.len();
    let mut trial = states.to_vec();
    let mut ps: Vec<Vec<_>> = states
        .iter()
        .map(|s| s.x.iter().map(|_| rng.normal_f64()).collect())
        .collect();
    let kinetic: Vec<_> = ps.iter().map(|p| 0.5 * norm2(p)).collect();
    let mut alive = vec![true; n];
    for _ in 0..length {
        let mut rows = Vec::with_capacity(n);
        for (i, s) in trial.iter_mut().enumerate() {
            let metric = &metrics[i % metrics.len()];
            if alive[i] {
                metric.kick(&mut ps[i], &s.grad);
                alive[i] = metric.drift(&mut s.x, &ps[i]);
            }
            // Keep a fixed batch size and charge even rejected lanes.
            rows.push(if alive[i] {
                s.x.clone()
            } else {
                states[i].x.clone()
            });
        }
        for (i, (lp, grad)) in latent_batch(target, chart, &rows)?.into_iter().enumerate() {
            if alive[i] && lp.is_finite() && grad.iter().all(|v| v.is_finite()) {
                metrics[i % metrics.len()].kick(&mut ps[i], &grad);
                trial[i].lp = lp;
                trial[i].grad = grad;
            } else {
                alive[i] = false;
            }
        }
    }
    let mut probabilities = Vec::with_capacity(n);
    let mut accepted = 0;
    for (i, next) in trial.into_iter().enumerate() {
        let ratio = next.lp - states[i].lp + kinetic[i] - 0.5 * norm2(&ps[i]);
        let prob = if alive[i] && ratio.is_finite() {
            ratio.min(0.).exp()
        } else {
            0.
        };
        if rng.uniform_f64() < prob {
            states[i] = next;
            accepted += 1;
        }
        probabilities.push(prob);
    }
    Ok((probabilities, accepted))
}

// Complementary pairs give a known total gradient count. Never carry the
// second half of a random pair from adaptation into retained sampling.
fn lengths(n: usize, rng: &mut Substream) -> Vec<usize> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n / 2 {
        let k = 4 + (rng.next_u32() % 9) as usize;
        out.extend([k, 16 - k]);
    }
    if n % 2 == 1 {
        out.push(8);
    }
    out
}

pub(super) fn cost(n: usize, count: usize) -> usize {
    n + 8 * (237 * 8 + count)
}

/// Run the standalone experiment with a fixed warmup and no thinning.
///
/// # Errors
/// Returns an error for unsupported sizes, insufficient budget, invalid
/// starting states, malformed gradients or failure to factor the metric.
pub fn sample_hmc(
    target: &impl Density,
    dim: usize,
    count: usize,
    budget: usize,
    seed: u64,
    method: Adaptation,
) -> Result<HmcRun, Failure> {
    let n = if method == Adaptation::Four { 4 } else { 8 };
    if !(1..=128).contains(&dim) || !(1..=100_000).contains(&count) || !count.is_multiple_of(n) {
        return Err(Failure::InvalidSize);
    }
    let multiplier = 8 / n;
    let warmup = 237 * multiplier;
    let evaluations = cost(n, count);
    if budget < evaluations {
        return Err(Failure::Budget);
    }
    let mut pilot = Substream::new(seed, PhaseDomain::Pilot, 8, 0);
    let mut production = Substream::new(seed, PhaseDomain::Production, 8, 0);
    let rows: Vec<Vec<_>> = (0..n)
        .map(|_| (0..dim).map(|_| 0.1 * pilot.normal_f64()).collect())
        .collect();
    let mut states = Vec::with_capacity(n);
    for ((lp, grad), x) in batch(target, &rows)?.into_iter().zip(rows) {
        if !lp.is_finite() || !grad.iter().all(|v| v.is_finite()) {
            return Err(Failure::InvalidOrigin);
        }
        states.push(State { x, grad, lp });
    }
    let groups = if method == Adaptation::Separate { n } else { 1 };
    let mut metrics: Vec<_> = (0..groups).map(|_| Metric::new(dim)).collect();
    let mut chart = None;
    for (i, k) in lengths(warmup, &mut pilot).into_iter().enumerate() {
        let (probs, _) = step(target, chart.as_ref(), &mut states, &metrics, k, &mut pilot)?;
        for (j, metric) in metrics.iter_mut().enumerate() {
            let mean = probs[j..].iter().step_by(groups).sum::<f64>() / number(n / groups);
            metric.tune(mean);
            if (32 * multiplier..192 * multiplier).contains(&i) {
                metric
                    .history
                    .extend(states[j..].iter().step_by(groups).map(|s| s.x.clone()));
            }
            if i + 1 == 192 && matches!(method, Adaptation::Linear | Adaptation::Warp) {
                let map = Chart::fit(&metric.history, method == Adaptation::Warp)?;
                for state in &mut states {
                    map.inverse(&mut state.x);
                    map.pull(&state.x, &mut state.lp, &mut state.grad);
                    if !state.lp.is_finite()
                        || !state.x.iter().chain(&state.grad).all(|v| v.is_finite())
                    {
                        return Err(Failure::Numerical);
                    }
                }
                chart = Some(map);
                *metric = Metric::new(dim);
                metric.log_step = 0.2_f64.ln();
            } else if [112 * multiplier, 192 * multiplier].contains(&(i + 1)) {
                metric.refit(dim)?;
            }
        }
    }
    let mut accepted = 0;
    let mut draws = Vec::with_capacity(count);
    for k in lengths(count / n, &mut production) {
        let (_, moved) = step(
            target,
            chart.as_ref(),
            &mut states,
            &metrics,
            k,
            &mut production,
        )?;
        accepted += moved;
        for state in &states {
            let x = chart
                .as_ref()
                .map_or_else(|| state.x.clone(), |map| map.physical(&state.x));
            if !x.iter().all(|v| v.is_finite()) {
                return Err(Failure::Numerical);
            }
            draws.push(x);
        }
    }
    Ok(HmcRun {
        draws,
        evaluations,
        accepted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct Normal(Cell<usize>);
    impl Density for Normal {
        fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
            self.0.set(self.0.get() + 1);
            if let Some(g) = gradient {
                for (v, w) in g.iter_mut().zip(x) {
                    *v = -*w;
                }
            }
            -0.5 * norm2(x)
        }
    }

    #[test]
    fn budgets_are_fixed_and_all_rows_count() {
        for method in [
            Adaptation::Pooled,
            Adaptation::Separate,
            Adaptation::Four,
            Adaptation::Linear,
            Adaptation::Warp,
        ] {
            let target = Normal(Cell::new(0));
            let cost = if method == Adaptation::Four {
                19972
            } else {
                19976
            };
            assert_eq!(
                sample_hmc(&target, 2, 600, cost - 1, 712, method).unwrap_err(),
                Failure::Budget
            );
            let run = sample_hmc(&target, 2, 600, cost, 712, method).unwrap();
            assert_eq!(target.0.get(), cost);
            assert_eq!(run.evaluations, cost);
            assert_eq!(run.draws.len(), 600);
            assert!(run.accepted > 0);
        }
    }

    #[test]
    fn warped_trajectory_reverses() {
        let target = Normal(Cell::new(0));
        let history: Vec<_> = (-20..=20)
            .flat_map(|i| {
                let a = f64::from(i) / 10.;
                [-1., 1.].map(move |sign| vec![a, sign * (0.5 * a).exp()])
            })
            .collect();
        let chart = Chart::fit(&history, true).unwrap();
        let metric = Metric {
            log_step: 0.06_f64.ln(),
            ..Metric::new(2)
        };
        let mut position = vec![0.4, -0.3];
        let mut momentum = vec![1.2, 0.8];
        let force = |row: &Vec<f64>| {
            latent_batch(&target, Some(&chart), std::slice::from_ref(row))
                .unwrap()
                .remove(0)
                .1
        };
        for _ in 0..2 {
            for _ in 0..11 {
                metric.kick(&mut momentum, &force(&position));
                assert!(metric.drift(&mut position, &momentum));
                metric.kick(&mut momentum, &force(&position));
            }
            for p in &mut momentum {
                *p = -*p;
            }
        }
        for (u, v) in position
            .into_iter()
            .chain(momentum)
            .zip([0.4, -0.3, 1.2, 0.8])
        {
            assert!((u - v).abs() < 1e-12);
        }
    }

    #[test]
    fn a_nondiagonal_step_reverses() {
        let metric = Metric {
            lower: vec![2., 0., -0.7, 1.3],
            ..Metric::new(2)
        };
        let mut x = [0.25, 1.5];
        let mut p = [-1.2, 0.8];
        for _ in 0..2 {
            metric.kick(&mut p, &[-x[0], -x[1]]);
            assert!(metric.drift(&mut x, &p));
            metric.kick(&mut p, &[-x[0], -x[1]]);
            p = p.map(|v| -v);
        }
        for (u, v) in x.into_iter().chain(p).zip([0.25, 1.5, -1.2, 0.8]) {
            assert!((u - v).abs() < 1e-14);
        }
    }
}
