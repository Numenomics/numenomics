//! Fit on a separate random stream, freeze, then correct every production move.
mod conditional;
mod ensemble;
mod radial;

use super::{Chart, Density, Failure, PhaseDomain, Substream, norm2, sample};
use conditional::{Conditional, grid::Grid};
use ensemble::Coupling;
pub use ensemble::Scatter;
pub use radial::search::Search;
use radial::{Radial, Tails};
use std::cell::Cell;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transport {
    Gaussian,
    Conditional,
    Radial,
    Grid,
    Fallback,
}

#[derive(Debug)]
pub struct TransportRun {
    pub draws: Vec<Vec<f64>>,
    pub evaluations: usize,
    pub accepted: usize,
    pub proposal: Transport,
}

struct Pilot<'a, T> {
    target: &'a T,
    calls: Cell<usize>,
    limit: usize,
}

impl<T: Density> Density for Pilot<'_, T> {
    fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        if self.calls.get() >= self.limit || !x.iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        self.calls.set(self.calls.get() + 1);
        self.target.evaluate(x, gradient)
    }
}

fn dimension(n: usize) -> f64 {
    f64::from(u32::try_from(n).expect("validated dimension"))
}

fn normal(rng: &mut Substream, d: usize) -> Vec<f64> {
    (0..d).map(|_| rng.normal_f64()).collect()
}

fn check(
    target: &impl Density,
    rng: &mut Substream,
    mut generate: impl FnMut(&mut Substream) -> (Vec<f64>, f64),
    tol: f64,
) -> bool {
    let mut baseline = None;
    (0..16).all(|_| {
        let (x, q) = generate(rng);
        let score = target.evaluate(&x, None) - q;
        score.is_finite() && (score - *baseline.get_or_insert(score)).abs() < tol
    })
}

// Proposal draws alone can miss a sizeable part of the target. Probe away
// from the fitted center too. This still cannot certify global coverage.
fn wide_check(
    target: &impl Density,
    d: usize,
    rng: &mut Substream,
    score: impl Fn(&[f64]) -> f64,
) -> bool {
    check(
        target,
        rng,
        |rng| {
            let x: Vec<_> = (0..d).map(|_| 3. * rng.normal_f64()).collect();
            let q = score(&x);
            (x, q)
        },
        1e-3,
    )
}

enum Proposal {
    Gaussian(Chart),
    Conditional(Conditional),
    Radial(Radial),
    Grid(Grid),
}
impl Proposal {
    fn propose(&self, rng: &mut Substream) -> (Vec<f64>, f64) {
        match self {
            Self::Gaussian(c) => {
                let z = normal(rng, c.center.len());
                (c.decode(&z), -0.5 * norm2(&z))
            }
            Self::Conditional(q) => q.propose(rng),
            Self::Radial(q) => q.propose(rng),
            Self::Grid(q) => q.propose(rng),
        }
    }

    fn fit(
        target: &impl Density,
        d: usize,
        rng: &mut Substream,
        config: Extension,
        inspect: impl FnOnce(&Radial),
    ) -> Option<Self> {
        if let Extension::Slices(search) = config {
            return Grid::discover(target, d, rng, search == SliceSearch::Oblique).map(Self::Grid);
        }
        let mut g = vec![0.; d];
        if !target.evaluate(&vec![0.; d], Some(&mut g)).is_finite() {
            return None;
        }
        if let Some(chart) = Chart::fit(target, d, g) {
            let probe = |rng: &mut Substream, scale: f64| {
                let mut z = normal(rng, d);
                for v in &mut z {
                    *v *= scale;
                }
                (chart.decode(&z), -0.5 * norm2(&z))
            };
            if check(target, rng, |r| probe(r, 1.), 1e-5)
                && check(target, rng, |r| probe(r, 4.), 1e-4)
            {
                return Some(Self::Gaussian(chart));
            }
        }
        let guarded = matches!(config, Extension::Guarded(_) | Extension::Ensemble(..));
        if let Some(q) = Conditional::find(target, d, rng, guarded) {
            return Some(Self::Conditional(q));
        }
        if let Extension::Grid(seed) | Extension::Guarded(seed) | Extension::Ensemble(seed, ..) =
            config
        {
            let mut probe = Substream::new(seed, PhaseDomain::Pilot, 3, 0);
            if let Some(q) = Grid::find(target, d, &mut probe, guarded) {
                return Some(Self::Grid(q));
            }
        }
        let extended = guarded || matches!(config, Extension::Mixture);
        let tails = match config {
            Extension::Ensemble(_, _, tails) => tails,
            _ if extended => Tails::Shared,
            _ => Tails::Single,
        };
        let q = Radial::fit(target, d, rng, tails)?;
        if extended {
            let accept = |q: &Radial, rng: &mut Substream| {
                check(
                    target,
                    rng,
                    |r| {
                        let x: Vec<_> = (0..d).map(|_| 3. * r.normal_f64()).collect();
                        let score = q.log_q(&x);
                        (x, score)
                    },
                    2.,
                ) && (0..3).all(|_| check(target, rng, |r| q.propose(r), 0.8))
            };
            let parent_ok = accept(&q, rng);
            if let Extension::Ensemble(seed, _, Tails::Search(search)) = config {
                let mut stream = Substream::new(seed, PhaseDomain::Pilot, 6, 0);
                if let Some(expanded) = q.expand(target, &mut stream, search)
                    && accept(&expanded, &mut stream)
                {
                    inspect(&expanded);
                    return Some(Self::Radial(expanded));
                }
            }
            inspect(&q);
            return parent_ok.then_some(Self::Radial(q));
        }
        inspect(&q);
        (wide_check(target, d, rng, |x| q.log_q(x)) && check(target, rng, |r| q.propose(r), 0.1))
            .then_some(Self::Radial(q))
    }
}

/// Replay an ensemble pilot and inspect even a subsequently rejected radial fit.
/// Only the observer sees the frozen score. It cannot change the pilot stream.
#[cfg(feature = "proposal-audit")]
pub fn audit_radial(
    target: &impl Density,
    d: usize,
    seed: u64,
    local: bool,
    search: Option<Search>,
    inspect: impl FnOnce(usize, &dyn Fn(&[f64]) -> f64),
) -> bool {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 2, 0);
    let tails = search.map_or(
        if local { Tails::Local } else { Tails::Shared },
        Tails::Search,
    );
    let config = Extension::Ensemble(seed, Coupling::Frame, tails);
    let fit = Proposal::fit(target, d, &mut rng, config, |q| {
        inspect(q.components(), &|x| q.log_q(x));
    });
    matches!(fit, Some(Proposal::Radial(_)))
}

/// Experiment 003. A short pilot chooses a proposal. A failed fit runs the
/// quadratic control, using only the remaining budget.
///
/// # Errors
/// Returns an error for invalid sizes, insufficient budget or numerical failure.
pub fn sample_transport(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
) -> Result<TransportRun, Failure> {
    run(target, d, count, budget, seed, Extension::None)
}

/// Experiment 004. Consider a numerical marginal when the analytical fits fail.
///
/// # Errors
/// Returns the same errors as [`sample_transport`].
pub fn sample_grid(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
) -> Result<TransportRun, Failure> {
    run(target, d, count, budget, seed, Extension::Grid(seed))
}

/// Experiment 005. Search around fitted modes and share a radial tail exponent.
///
/// # Errors
/// Returns the same errors as [`sample_transport`].
pub fn sample_mixture(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
) -> Result<TransportRun, Failure> {
    run(target, d, count, budget, seed, Extension::Mixture)
}

/// Experiment 006. Validate fitted maps away from the typical set before freezing.
///
/// # Errors
/// Returns the same errors as [`sample_transport`].
pub fn sample_guarded(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
) -> Result<TransportRun, Failure> {
    run(target, d, count, budget, seed, Extension::Guarded(seed))
}

/// Experiment 007. One separate final move per incumbent with dependent innovations.
/// Outputs are dependent and do not form a sequential trajectory.
///
/// # Errors
/// Returns the same errors as [`sample_transport`].
pub fn sample_ensemble(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
) -> Result<TransportRun, Failure> {
    run(
        target,
        d,
        count,
        budget,
        seed,
        Extension::Ensemble(seed, Coupling::Frame, Tails::Shared),
    )
}

/// Experiment 009. Use separate radial exponents when peak fits disagree.
///
/// # Errors
/// Returns the same errors as [`sample_transport`].
pub fn sample_local_tails(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
) -> Result<TransportRun, Failure> {
    run(
        target,
        d,
        count,
        budget,
        seed,
        Extension::Ensemble(seed, Coupling::Frame, Tails::Local),
    )
}

/// Experiment 010. Search for a missing peak in local precision coordinates.
///
/// # Errors
/// Returns the same errors as [`sample_transport`].
pub fn sample_search(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
    search: Search,
) -> Result<TransportRun, Failure> {
    run(
        target,
        d,
        count,
        budget,
        seed,
        Extension::Ensemble(seed, Coupling::Frame, Tails::Search(search)),
    )
}

/// Experiment 011. Stratify component radii and optionally balance directions.
///
/// # Errors
/// Returns the same errors as [`sample_transport`].
pub fn sample_scatter(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
    method: Scatter,
) -> Result<TransportRun, Failure> {
    run(
        target,
        d,
        count,
        budget,
        seed,
        Extension::Ensemble(
            seed,
            Coupling::Scatter(method),
            Tails::Search(Search::Guided),
        ),
    )
}

/// Experiment 007 control. Use independent noise for the final moves.
///
/// # Errors
/// Returns the same errors as [`sample_transport`].
pub fn sample_uncoupled(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
) -> Result<TransportRun, Failure> {
    run(
        target,
        d,
        count,
        budget,
        seed,
        Extension::Ensemble(seed, Coupling::Independent, Tails::Shared),
    )
}

/// Experiment 008. Also stratify the conditional driver or radial scale.
///
/// # Errors
/// Returns the same errors as [`sample_transport`].
pub fn sample_ranked(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
) -> Result<TransportRun, Failure> {
    run(
        target,
        d,
        count,
        budget,
        seed,
        Extension::Ensemble(seed, Coupling::Ranked, Tails::Shared),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceSearch {
    Coordinate,
    Oblique,
}

/// Experiment 014. Search for Gaussian slices and otherwise use pooled HMC.
///
/// # Errors
/// Returns an error on unsupported size, budget exhaustion or numerical failure.
pub fn sample_slices(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
    search: SliceSearch,
) -> Result<TransportRun, Failure> {
    if !(1..=128).contains(&d) || !(1..=100_000).contains(&count) || !count.is_multiple_of(8) {
        return Err(Failure::InvalidSize);
    }
    run(target, d, count, budget, seed, Extension::Slices(search))
}

#[derive(Clone, Copy)]
enum Extension {
    Slices(SliceSearch),
    None,
    Grid(u64),
    Guarded(u64),
    Ensemble(u64, Coupling, Tails),
    Mixture,
}

fn fallback(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
    calls: usize,
    slices: bool,
) -> Result<TransportRun, Failure> {
    let remaining = budget - calls;
    let (draws, evaluations, accepted) = if slices {
        let run = super::sample_hmc(target, d, count, remaining, seed, super::Adaptation::Pooled)?;
        (run.draws, run.evaluations, run.accepted)
    } else {
        let run = sample(
            target,
            d,
            count,
            remaining,
            seed,
            super::Coordinates::LocalQuadratic,
        )?;
        (run.draws, run.evaluations, run.accepted)
    };
    Ok(TransportRun {
        draws,
        evaluations: calls + evaluations,
        accepted,
        proposal: Transport::Fallback,
    })
}

fn run(
    target: &impl Density,
    d: usize,
    count: usize,
    budget: usize,
    seed: u64,
    config: Extension,
) -> Result<TransportRun, Failure> {
    if !(1..=1024).contains(&d) || count == 0 || u32::try_from(count).is_err() {
        return Err(Failure::InvalidSize);
    }
    let reserve = count
        .checked_mul(4)
        .and_then(|v| v.checked_add(258 + d))
        .ok_or(Failure::Budget)?;
    let slices = matches!(config, Extension::Slices(_));
    let limit = if slices {
        budget
            .checked_sub(super::hmc::cost(8, count))
            .ok_or(Failure::Budget)?
            .min(12_000)
    } else {
        budget.checked_sub(reserve).ok_or(Failure::Budget)?
    };
    let pilot = Pilot {
        target,
        limit,
        calls: Cell::new(0),
    };
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, if slices { 9 } else { 2 }, 0);
    let fitted = Proposal::fit(&pilot, d, &mut rng, config, |_| {});
    let Some(q) = fitted else {
        return fallback(target, d, count, budget, seed, pilot.calls.get(), slices);
    };
    let proposal = match &q {
        Proposal::Gaussian(_) => Transport::Gaussian,
        Proposal::Conditional(_) => Transport::Conditional,
        Proposal::Radial(_) => Transport::Radial,
        Proposal::Grid(_) => Transport::Grid,
    };
    let (mut current, initial_q) = q.propose(&mut rng);
    if !current.iter().all(|v| v.is_finite()) {
        return Err(Failure::Numerical);
    }
    let mut score = target.evaluate(&current, None) - initial_q;
    if !score.is_finite() {
        return Err(Failure::Numerical);
    }
    let coupling = match config {
        Extension::Ensemble(_, coupled, _) => Some(coupled),
        Extension::Slices(_) => Some(Coupling::Frame),
        _ => None,
    };
    let mut scores = Vec::new();
    let mut draws = Vec::with_capacity(count);
    let mut accepted = 0;
    for start in (0..count).step_by(128) {
        let (rows, ratios): (Vec<_>, Vec<_>) = (start..count.min(start + 128))
            .map(|step| {
                let mut rng = Substream::new(seed, PhaseDomain::Production, 0, step as u64);
                let (x, lp) = q.propose(&mut rng);
                (x, (lp, rng.uniform_f64().ln()))
            })
            .unzip();
        if !rows.iter().flatten().all(|v| v.is_finite()) {
            return Err(Failure::Numerical);
        }
        let values = target.log_densities(&rows);
        if values.len() != rows.len() {
            return Err(Failure::Numerical);
        }
        for ((x, (lp, u)), p) in rows.into_iter().zip(ratios).zip(values) {
            let next = p - lp;
            if !lp.is_finite() || next.is_nan() || next == f64::INFINITY {
                return Err(Failure::Numerical);
            }
            if u < next - score {
                current = x;
                score = next;
                accepted += 1;
            }
            if coupling.is_some() {
                scores.push(score);
            }
            draws.push(current.clone());
        }
    }
    if let Some(coupled) = coupling {
        accepted += ensemble::finish(target, &q, &mut draws, &scores, seed, coupled)?;
    }
    Ok(TransportRun {
        draws,
        evaluations: pilot.calls.get() + count + 1 + scores.len(),
        accepted,
        proposal,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Counted {
        calls: Cell<usize>,
        blocks: Cell<usize>,
        batched: bool,
    }

    impl Density for Counted {
        fn evaluate(&self, x: &[f64], gradient: Option<&mut [f64]>) -> f64 {
            self.calls.set(self.calls.get() + 1);
            if let Some(g) = gradient {
                for (v, w) in g.iter_mut().zip(x) {
                    *v = -*w;
                }
            }
            -0.5 * norm2(x)
        }

        fn log_densities(&self, rows: &[Vec<f64>]) -> Vec<f64> {
            if self.batched {
                self.calls.set(self.calls.get() + rows.len());
                self.blocks.set(self.blocks.get() + 1);
                rows.iter().map(|x| -0.5 * norm2(x)).collect()
            } else {
                rows.iter().map(|x| self.evaluate(x, None)).collect()
            }
        }
    }

    #[test]
    fn declined_slice_preserves_stream_and_charges_probes() {
        let target = Counted {
            calls: Cell::new(0),
            blocks: Cell::new(0),
            batched: true,
        };
        let parent =
            crate::sample_hmc(&target, 3, 600, 19976, 37, crate::Adaptation::Pooled).unwrap();
        for budget in [19976, 20000, 32000] {
            target.calls.set(0);
            let run = sample_slices(&target, 3, 600, budget, 37, SliceSearch::Oblique).unwrap();
            assert_eq!(run.proposal, Transport::Fallback);
            assert_eq!(run.evaluations, target.calls.get());
            assert!(run.evaluations <= budget);
            assert_eq!(run.draws, parent.draws);
            assert_eq!(run.accepted, parent.accepted);
            if budget == 20000 {
                assert_eq!(run.evaluations, budget);
            }
        }
    }

    #[test]
    fn separate_moves_charge_every_row() {
        let target = Counted {
            calls: Cell::new(0),
            blocks: Cell::new(0),
            batched: true,
        };
        let run = sample_ensemble(&target, 4, 300, 2000, 37).unwrap();
        assert_eq!(run.accepted, 600);
        assert_eq!(run.draws.len(), 300);
        assert_eq!(run.evaluations, target.calls.get());
        assert_eq!(target.blocks.get(), 6);
        let control = sample_uncoupled(&target, 4, 300, 2000, 37).unwrap();
        assert_eq!(control.evaluations, run.evaluations);
        assert_ne!(control.draws, run.draws);
    }

    #[test]
    fn exact_budget_and_order_across_batch_boundaries() {
        let run = |batched, budget| {
            let target = Counted {
                calls: Cell::new(0),
                blocks: Cell::new(0),
                batched,
            };
            let result = sample_transport(&target, 3, 259, budget, 77).unwrap();
            assert_eq!(target.calls.get(), result.evaluations);
            assert!(result.evaluations <= budget);
            if result.proposal == Transport::Gaussian && batched {
                assert_eq!(target.blocks.get(), 3);
            }
            result
        };
        let batch = run(true, 3000);
        assert_eq!(batch.proposal, Transport::Gaussian);
        assert_eq!(batch.draws, run(false, 3000).draws);
        assert_eq!(run(true, 4 * 259 + 261).proposal, Transport::Fallback);
    }
}
