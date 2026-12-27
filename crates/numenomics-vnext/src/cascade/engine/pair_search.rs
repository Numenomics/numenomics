//! Search for a mode over a pair of points instead of a point.
//!
//! The density of a hierarchical model grows without bound where a group scale goes to zero and
//! the effects to their mean, and an ascent of `log p` runs into that neck. The mean of `log p` over
//! two points `x + h` and `x - h`,
//!
//! `F(x) = (log p(x + h) + log p(x - h)) / 2`,
//!
//! is bounded above on a centred funnel iff `h` moves the effects (`pair_funnel_bddBelow_iff`), which
//! a normal `h` does almost surely. On a Gaussian basin `F` has the same maximiser as `log p`
//! (`pair_quadratic_isMinOn_iff`). Other spikes, such as the scale of the residuals going to zero, are
//! not covered: there `F` may be as unbounded as `log p`.
//!
//! `F` being bounded, its values can be compared, so a lane also hops: it perturbs its best point,
//! ascends again, and keeps the better of the two. That leaves modes that are not the highest. Each
//! `h` gives another `F`, and with an `h` drawn anew a lane can run in a circle
//! (`redrawn_offset_can_cycle`), so each lane compares under one `h` (`lane_pair_antitone`).
//!
//! `F` is not a mass. It chooses where one explorer starts, and says nothing about which basin may
//! be dropped (`basin_evidence`). The theorems are in `Cascade.Certificates.PairSearch` (pudding).

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::Substream;

use super::scout::{AscentLimits, BasinUnits, DiscoveredBasin, RawScoutEndpoint, ascend};
use crate::target::Target;

/// Half distance of the pair, in local scales, and iterations of each stage of an ascent: from a
/// smooth picture of the density to a sharp one. A lane compares its ends under the last.
const STAGES: [(f64, usize); 3] = [(2.4, 50), (0.8, 50), (0.24, 100)];
/// Standard deviation of the start and of each hop, in local scales.
const REACH: f64 = 16.0;
/// Ascents that a lane adds to its first two: one for the scales, one from its start.
const HOPS: usize = 4;

/// Iterations that take the end of a lane from the edge of a neck, where chains move slowly, some
/// way back to the mass. They run under the second stage: the pair of the first is so wide that it can
/// straddle two modes, and then ends on the saddle between them.
const WIDENING_ITERS: usize = 25;

/// `F` for the offset `half`.
struct Pair<'a, T: Target + ?Sized> {
    target: &'a T,
    half: Vec<f64>,
}

impl<T: Target + ?Sized> Target for Pair<'_, T> {
    fn dim(&self) -> usize {
        self.half.len()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        self.log_density_grad(x, &mut vec![0.0; x.len()])
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let mut at: Vec<f64> = x.iter().zip(&self.half).map(|(x, h)| x + h).collect();
        let up = self.target.log_density_grad(&at, grad);
        if !up.is_finite() {
            return f64::NEG_INFINITY;
        }
        for (at, (x, h)) in at.iter_mut().zip(x.iter().zip(&self.half)) {
            *at = x - h;
        }
        let mut other = vec![0.0; x.len()];
        let down = self.target.log_density_grad(&at, &mut other);
        for (g, o) in grad.iter_mut().zip(other) {
            *g = 0.5 * (*g + o);
        }
        0.5 * (up + down)
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unknown
    }
}

/// The `F` of each stage, for offsets drawn once.
struct Stages<'a, T: Target + ?Sized>([(Pair<'a, T>, AscentLimits); 3]);

impl<'a, T: Target + ?Sized> Stages<'a, T> {
    fn draw(target: &'a T, rng: &mut Substream) -> Self {
        Self(STAGES.map(|(width, iters)| {
            let half = normals(target.dim(), width, rng);
            let evals = 2 * iters;
            (Pair { target, half }, AscentLimits { iters, evals })
        }))
    }

    /// Hop away from `from` and ascend through all stages.
    #[allow(clippy::cast_precision_loss)]
    fn ascend_near(&self, from: &[f64], rng: &mut Substream) -> RawScoutEndpoint {
        let d = from.len();
        let start = from.iter().zip(normals(d, REACH, rng)).map(|(x, z)| x + z);
        let up = |x, (pair, limits): &(Pair<'a, T>, AscentLimits)| {
            ascend(pair, x, *limits, REACH * (d as f64).sqrt())
        };
        let [first, rest @ ..] = &self.0;
        let end = up(start.collect(), first);
        rest.iter().fold(end, |end, stage| up(end.mode, stage))
    }

    #[allow(clippy::cast_precision_loss)]
    fn widen(&self, from: Vec<f64>) -> Vec<f64> {
        let max_step = REACH * (from.len() as f64).sqrt();
        let limits = AscentLimits {
            iters: WIDENING_ITERS,
            evals: 2 * WIDENING_ITERS,
        };
        ascend(&self.0[1].0, from, limits, max_step).mode
    }
}

fn normals(d: usize, sd: f64, rng: &mut Substream) -> Vec<f64> {
    (0..d).map(|_| sd * rng.normal_f64()).collect()
}

/// `basin` with the ratios of its scales corrected by one ascent. Their geometric mean stays.
///
/// A scout that ran into a neck hardly tells the scales of different coordinates apart.
#[allow(clippy::cast_precision_loss)]
fn with_learned_scales<T: Target + ?Sized>(
    target: &T,
    basin: &DiscoveredBasin,
    rng: &mut Substream,
) -> DiscoveredBasin {
    let d = basin.mode.len();
    let units = BasinUnits { target, basin };
    let end = Stages::draw(&units, rng).ascend_near(&vec![0.0; d], rng);
    let mean_ln = end.diag_scale.iter().map(|s| s.ln()).sum::<f64>() / d as f64;
    let ratios = end.diag_scale.iter().map(|s| s / mean_ln.exp());
    DiscoveredBasin {
        diag_scale: basin
            .diag_scale
            .iter()
            .zip(ratios)
            .map(|(s, r)| s * r)
            .collect(),
        ..basin.clone()
    }
}

/// Run one lane: from a start dispersed about `basin`, ascend and hop. Returns a point near the end
/// with the highest `F`, or the start if `F` was finite nowhere.
///
/// All lengths are in local scales, so the units of the parameters do not matter (`pair_affine`).
///
/// Only `rng` tells lanes about the same basin apart: they are as independent as their random
/// numbers, and each counts as one dispersed start. The best of several would not
/// (`best_of_four_breaks_goodTuring`).
pub(super) fn pair_search<T: Target + ?Sized>(
    target: &T,
    basin: &DiscoveredBasin,
    rng: &mut Substream,
) -> Vec<f64> {
    let basin = with_learned_scales(target, basin, rng);
    let units = BasinUnits {
        target,
        basin: &basin,
    };
    let stages = Stages::draw(&units, rng);
    let mut best = stages.ascend_near(&vec![0.0; basin.mode.len()], rng);
    for _ in 0..HOPS {
        let next = stages.ascend_near(&best.mode, rng);
        if next.mode_lp > best.mode_lp {
            best = next;
        }
    }
    units.point(&stages.widen(best.mode))
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::PhaseDomain;

    use super::*;
    use crate::cascade::plan::{BudgetedTarget, EvalBudget};
    use crate::sampling::{self, StreamTag};
    use crate::target::FnTarget;

    /// A density given by its value and gradient alone.
    fn density(
        d: usize,
        f: impl Fn(&[f64], &mut [f64]) -> f64 + Send + Sync + Copy,
    ) -> impl Target {
        FnTarget::new(d, move |x: &[f64]| f(x, &mut vec![0.0; d]), f)
    }

    /// Effects `x[1..] ~ N(0, exp(2 x[0]))` with a flat prior on their log-scale `x[0]`: `log p`
    /// has no bound, and no mode.
    fn funnel(x: &[f64], g: &mut [f64]) -> f64 {
        let n = (x.len() - 1) as f64;
        let precision = (-2.0 * x[0]).exp();
        let ss: f64 = x[1..].iter().map(|c| c * c).sum();
        g[0] = precision * ss - n;
        for (g, c) in g[1..].iter_mut().zip(&x[1..]) {
            *g = -precision * c;
        }
        -n * x[0] - 0.5 * precision * ss
    }

    /// `0.9 N(-3 e, I) + 0.1 N(3 e, I)`, where `e` is the first axis.
    fn mixture(x: &[f64], g: &mut [f64]) -> f64 {
        let level = |weight: f64, at: f64| {
            let rest: f64 = x[1..].iter().map(|v| v * v).sum();
            weight.ln() - 0.5 * ((x[0] - at).powi(2) + rest)
        };
        let (a, b) = (level(0.9, -3.0), level(0.1, 3.0));
        let lp = a.max(b) + (-(a - b).abs()).exp().ln_1p();
        for (g, x) in g.iter_mut().zip(x) {
            *g = -x;
        }
        g[0] += -3.0 * (a - lp).exp() + 3.0 * (b - lp).exp();
        lp
    }

    fn basin(mode: Vec<f64>, diag_scale: Vec<f64>) -> DiscoveredBasin {
        DiscoveredBasin {
            mode,
            diag_scale,
            mode_lp: 0.0,
            elbo: 0.0,
            weight: 1.0,
            hit_count: 1,
            converged: false,
            local_chol: None,
        }
    }

    fn lane<T: Target + ?Sized>(target: &T, about: &DiscoveredBasin, stream: u64) -> Vec<f64> {
        let mut rng = sampling::stream(7, PhaseDomain::Pilot, stream, StreamTag::Island, 0);
        pair_search(target, about, &mut rng)
    }

    #[test]
    fn a_funnel_swallows_a_point_but_not_a_pair() {
        let d = 21;
        let target = density(d, funnel);
        let limits = AscentLimits {
            iters: 200,
            evals: 400,
        };
        for stream in 0..8 {
            let mut rng = sampling::stream(7, PhaseDomain::Pilot, stream, StreamTag::Fit, 0);
            let start: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            let half: Vec<f64> = (0..d).map(|_| 0.24 * rng.normal_f64()).collect();
            let neck = (half[1..].iter().map(|h| h * h).sum::<f64>() / 20.0).sqrt();
            let point = ascend(&target, start.clone(), limits, 4.0);
            assert!(
                !point.converged && point.mode[0] < neck.ln() - 1.0,
                "{}",
                point.mode[0]
            );
            let pair = ascend(
                &Pair {
                    target: &target,
                    half,
                },
                start,
                limits,
                4.0,
            );
            assert!(pair.converged, "{stream}");
            // Where the effects of the pair look like draws (`pair_funnel_attained`).
            assert!((pair.mode[0] - neck.ln()).abs() < 0.3, "{}", pair.mode[0]);
        }
        let about = basin(vec![0.0; d], vec![0.2; d]);
        for stream in 0..8 {
            let end = lane(&target, &about, stream);
            // Out of the neck again: a scale of 0.2 per effect is `ln 0.2 = -1.6`.
            assert!((-3.0..1.0).contains(&end[0]), "{stream}: {}", end[0]);
        }
    }

    #[test]
    fn invents_no_mode_in_a_mixture() {
        let d = 20;
        let target = density(d, mixture);
        let about = basin(vec![0.0; d], vec![1.0; d]);
        for stream in 0..24 {
            let x = lane(&target, &about, stream);
            let rest: f64 = x[1..].iter().map(|v| v * v).sum();
            assert!((x[0].abs() - 3.0).powi(2) + rest < 1.0, "{x:?}");
        }
    }

    /// A change of units by powers of two is exact, so it changes nothing.
    #[test]
    fn units_do_not_matter() {
        let d = 9;
        let unit = |j: usize| 2.0_f64.powi(j as i32 - 4);
        let scaled = density(d, move |x, g| {
            let y: Vec<f64> = (0..d).map(|j| x[j] / unit(j)).collect();
            let lp = funnel(&y, g);
            for (j, g) in g.iter_mut().enumerate() {
                *g /= unit(j);
            }
            lp
        });
        let about = basin(vec![0.5; d], vec![0.25; d]);
        let about_scaled = basin(
            (0..d).map(|j| 0.5 * unit(j)).collect(),
            (0..d).map(|j| 0.25 * unit(j)).collect(),
        );
        for stream in 0..4 {
            let x = lane(&density(d, funnel), &about, stream);
            let y = lane(&scaled, &about_scaled, stream);
            assert!((0..d).all(|j| y[j] == x[j] * unit(j)), "{x:?} {y:?}");
        }
    }

    #[test]
    fn learns_scales_that_differ_a_hundredfold() {
        let d = 21;
        let sd = |j: usize| 10.0_f64.powf(j as f64 / 10.0 - 1.0);
        let target = density(d, move |x, g| {
            for (j, (g, x)) in g.iter_mut().zip(x).enumerate() {
                *g = -x / sd(j).powi(2);
            }
            0.5 * g.iter().zip(x).map(|(g, x)| g * x).sum::<f64>()
        });
        let mut rng = sampling::stream(7, PhaseDomain::Pilot, 0, StreamTag::Island, 0);
        let learned = with_learned_scales(&target, &basin(vec![0.0; d], vec![1.0; d]), &mut rng);
        for (j, s) in learned.diag_scale.iter().enumerate() {
            assert!((0.5..2.0).contains(&(s / sd(j))), "{j}: {s} for {}", sd(j));
        }
    }

    #[test]
    fn keeps_to_the_budget_and_repeats_itself() {
        let d = 9;
        let target = density(d, funnel);
        let about = basin(vec![0.0; d], vec![0.5; d]);
        let run = |cap: u64| {
            let budget = EvalBudget::new(cap);
            let end = lane(
                &BudgetedTarget::new(&target, &budget, u64::MAX, u64::MAX, None),
                &about,
                3,
            );
            (end, budget.used())
        };
        let (whole, cost) = run(u64::MAX);
        let most: usize = STAGES.iter().map(|(_, iters)| 2 * (2 * iters + 1)).sum();
        let most = (HOPS + 2) * most + 2 * (2 * WIDENING_ITERS + 1);
        assert!(cost <= most as u64, "{cost}");
        assert_eq!(run(u64::MAX), (whole.clone(), cost));
        assert_eq!(run(cost), (whole, cost));
        for part in 0..16 {
            let cap = cost * part / 16;
            let (end, used) = run(cap);
            assert!(used <= cap && end.iter().all(|v| v.is_finite()), "{part}");
        }
    }
}
