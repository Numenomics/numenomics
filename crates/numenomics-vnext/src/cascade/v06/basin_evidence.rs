//! How much posterior mass the basin holds that a set of chains explored.
//!
//! Chains that sit in different basins of a multimodal posterior each look converged, and
//! nothing measured inside one basin tells whether it matters. What decides is the mass of
//! the basin, `Z_B = ∫_B exp(lp)`. [`log_mass`] estimates it by bridge sampling (Meng & Wong
//! 1996) between the draws and a reference density of known mass:
//!
//! - The reference is the posterior predictive of a Gaussian fitted to the draws, a
//!   multivariate t whose spread grows by itself when draws are scarce. The estimate is
//!   therefore exactly invariant under affine maps of the parameters. Scores built from
//!   per-coordinate scales are not: for a Gaussian basin with covariance `S` they are off by
//!   `¼ Σ_j ln(S_jj / (S⁻¹)_jj) − ½ ln det S`, tens of nats for a rotated ridge.
//! - It is cross-fitted over time: the first half of every chain fits the reference that the
//!   second half is weighed against, and vice versa. A chain that still drifts disagrees with
//!   itself and reports a wide interval.
//!
//! # Error bound
//!
//! With `r = exp(lp) / q`, draws from `q` average `r` to the mass of the whole posterior, and
//! the bridge identity `Z E_p[h / (h + r)] = h E_q[r / (h + r)]` ties the mass `Z` of a basin to
//! the draws `p` inside it. From either one follows, for every candidate mass, a product over the
//! draws whose expectation is at most one if the candidate is right ([`log_e_total`],
//! [`log_e_basin`]). By Markov's inequality it exceeds `1 / p` with probability at most `p`, so
//! the candidates for which it does not are a confidence interval, at every sample size and for
//! every shape of the basin. No variance has to be estimated, which is what misleads a standard
//! error when the overlap is small: the interval then becomes wide instead.
//!
//! The lower bound is one on the whole posterior and needs nothing from the chains. The upper
//! bound on a basin does. Every chain is judged on its own and the widest bound counts, so the
//! chains need not have mixed: each may sample a part of the basin with an unknown share of its
//! mass. The mean over the draws of all chains would assume those shares, and can be off by any
//! amount if the chains disagree. `BasinEvidence.lean` in `pudding` proves the identity, the
//! bounds under exactly these premises, and how much mass is lost by dropping basins on them.
//!
//! What remains is that the draws of a chain are counted by their effective number, as if they
//! were that many independent ones. A chain still on its way has few, which widens the bound.
//! The bounds are those of one decision with given groups of chains, not of all rounds taken
//! together, and a part of the basin that no chain entered is beyond any such statement.
//!
//! [`negligible`] drops a basin only if the bounds prove it negligible, by a rule verified
//! with `cargo anneal` (`numenomics_kernels::basin_evidence`). A basin that cannot be weighed
//! is never dropped.

use numenomics_core::rng::Substream;
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_ir::special::digamma;
use numenomics_kernels::basin_evidence::basin_evidence_excludes;

use super::coordinate_symmetry::{CoordinateSymmetry, SignedPermutation};
use crate::linalg;
use crate::num::lgamma;
use crate::sampling;

/// True log-mass gap in nats beyond which a basin is negligible: `exp(-15) < 3.1e-7`.
pub(crate) const NEGLIGIBLE_GAP_NATS: f64 = 15.0;

/// Largest probability, per decision, of dropping a given basin that is not negligible. It takes
/// a failure of the lower bound on the mass of the posterior or of the upper one on that of the
/// basin, and each gets one half.
const WRONG_DROP_PROBABILITY: f64 = 1e-3;

/// Reference draws per draw of a chain. They cost one evaluation, a transition costs dozens.
const REFERENCE_DRAWS: usize = 4;

/// Largest drop below the lower of two centres, in nats, that still counts as one basin.
const CONNECTED_DROP_NATS: f64 = super::scout::MERGE_BARRIER_NATS;

/// Chance of telling two chains of one basin apart. Affects only the effort: see
/// [`group_chains`].
const FALSE_SPLIT_PROBABILITY: f64 = 0.05;

/// Draws that a chain keeps at least when its burn-in is dropped, see [`settled_from`].
const MIN_SETTLED: usize = 16;

/// Share of the allowed error that a chain gives up with every half that it drops.
const CUT: f64 = 0.1;

/// Degrees of freedom above which the reference keeps no heavier tails.
const MAX_REFERENCE_DOF: f64 = 8.0;

/// Draws of one chain in time order, with the log-density of each.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Chain<'a> {
    pub(crate) draws: &'a [Vec<f64>],
    pub(crate) levels: &'a [f64],
    /// How often its older half was dropped, see [`settled_from`].
    pub(crate) cuts: u32,
}

/// What the draws in a basin tell about its log mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LogMass {
    /// Estimate.
    pub(crate) value: f64,
    /// Lower bound on the log mass of the whole posterior. It rests on draws from the reference
    /// alone, which may reach into other basins, and on no assumption about the chains.
    pub(crate) lower: f64,
    /// Upper bound on the log mass of the basin.
    pub(crate) upper: f64,
}

/// Draws, over `n_chains` chains of equal length, that should weigh a `d`-dimensional basin well.
///
/// The bounds tighten once enough draws fall where the basin and its reference overlap. For a
/// Gaussian basin, the divergence between the two depends on nothing but `d` and the number of
/// draws `n` behind the reference ([`predictive_divergence`]), and `exp(−KL / 2)` stands in for the
/// overlap. This is the least `n` that leaves each chain as many draws there as its bound asks for,
/// twice for both halves. It grows like `d²`. Only the effort depends on it: with fewer draws, or a
/// basin that is far from Gaussian, the bounds are wider but hold all the same.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn draws_to_weigh(d: usize, n_chains: usize) -> usize {
    let per_chain = |n: usize| n as f64 / n_chains as f64;
    let mut n = d + 2;
    while per_chain(n) * (-0.5 * predictive_divergence(n, d)).exp()
        < (2.0 / WRONG_DROP_PROBABILITY).ln()
    {
        n += 1 + n / 32;
    }
    2 * n
}

/// Expected `KL(N(m, S) ‖ q)` when `q` is the posterior predictive of a `d`-dimensional
/// Gaussian given `n` of its draws. Exact, and the same for every `m` and `S`.
#[allow(clippy::cast_precision_loss)]
fn predictive_divergence(n: usize, d: usize) -> f64 {
    let (n_f, d_f) = (n as f64, d as f64);
    let rest = 0.5 * (n - d) as f64;
    let log_det: f64 = (1..=d).map(|i| digamma(0.5 * (n - i) as f64)).sum();
    lgamma(rest) - lgamma(0.5 * n_f)
        + 0.5 * (d_f * (n_f.recip().ln_1p() - 1.0) + log_det)
        + 0.5 * n_f * (digamma(0.5 * n_f) - digamma(rest))
}

/// Estimate the log mass of the basin explored by `chains`, one of `n_basins` to be compared. Costs
/// about [`REFERENCE_DRAWS`] calls of `log_density` per draw.
///
/// `None` if the draws do not determine a reference: too few, or in a subspace.
pub(crate) fn log_mass(
    chains: &[Chain<'_>],
    n_basins: usize,
    mut log_density: impl FnMut(&[f64]) -> f64,
    rng: &mut Substream,
) -> Option<LogMass> {
    let d = chains.iter().find_map(|c| c.draws.first())?.len();
    let mut halves = [Half::default(), Half::default()];
    for chain in chains {
        let half = chain.draws.len() / 2;
        halves[0].draws.push(&chain.draws[..half]);
        halves[0].log_density.push(&chain.levels[..half]);
        halves[1].draws.push(&chain.draws[half..]);
        halves[1].log_density.push(&chain.levels[half..]);
    }
    let cuts = chains.iter().map(|c| c.cuts).max().unwrap_or(0);
    let [first, second] = halves;
    let a = bridge(&first, &second, d, n_basins, cuts, &mut log_density, rng)?;
    let b = bridge(&second, &first, d, n_basins, cuts, &mut log_density, rng)?;
    Some(LogMass {
        value: 0.5 * (a.value + b.value),
        lower: a.lower.max(b.lower),
        upper: a.upper.max(b.upper),
    })
}

/// Draws of one time half with their log-densities, by chain.
#[derive(Default)]
struct Half<'a> {
    draws: Vec<&'a [Vec<f64>]>,
    log_density: Vec<&'a [f64]>,
}

impl Half<'_> {
    fn len(&self) -> usize {
        self.draws.iter().map(|c| c.len()).sum()
    }
}

/// Multivariate t density `t_dof(mean, L Lᵀ)`.
struct Reference {
    mean: Vec<f64>,
    chol: Vec<f64>,
    dof: f64,
    log_norm: f64,
}

impl Reference {
    /// Posterior predictive of a Gaussian under the invariant prior, given the draws of
    /// `half`: `t_{n-d}(mean, (n+1) / (n (n-d)) S)` with the scatter matrix `S`.
    #[allow(clippy::cast_precision_loss)]
    fn fit(half: &Half<'_>, d: usize) -> Option<Self> {
        let n = half.len();
        if n < d + 2 {
            return None;
        }
        let n_f = n as f64;
        let draws = || half.draws.iter().copied().flatten();
        let mut mean = vec![0.0_f64; d];
        for x in draws() {
            for (m, v) in mean.iter_mut().zip(x) {
                *m += v / n_f;
            }
        }
        let mut chol = vec![0.0_f64; d * d];
        let mut centred = vec![0.0_f64; d];
        for x in draws() {
            for ((c, v), m) in centred.iter_mut().zip(x).zip(&mean) {
                *c = v - m;
            }
            for i in 0..d {
                for j in 0..=i {
                    chol[i * d + j] += centred[i] * centred[j];
                }
            }
        }
        let spread = (n_f + 1.0) / (n_f * (n - d) as f64);
        for i in 0..d {
            for j in 0..=i {
                let v = chol[i * d + j] * spread;
                chol[i * d + j] = v;
                chol[j * d + i] = v;
            }
        }
        linalg::cholesky(&mut chol, d).ok()?;
        let dof = ((n - d) as f64).min(MAX_REFERENCE_DOF);
        let d_f = d as f64;
        let log_norm = lgamma(0.5 * (dof + d_f))
            - lgamma(0.5 * dof)
            - 0.5 * d_f * (dof * std::f64::consts::PI).ln()
            - 0.5 * linalg::chol_log_det(&chol, d);
        log_norm.is_finite().then_some(Self {
            mean,
            chol,
            dof,
            log_norm,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn log_density(&self, x: &[f64]) -> f64 {
        let d = self.mean.len();
        let mut z: Vec<f64> = x.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        linalg::solve_lower(&self.chol, d, &mut z);
        let r2 = linalg::dot(&z, &z);
        self.log_norm - 0.5 * (self.dof + d as f64) * (r2 / self.dof).ln_1p()
    }

    fn draw(&self, rng: &mut Substream) -> Vec<f64> {
        let d = self.mean.len();
        let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let chi2 = 2.0 * sampling::gamma(rng, 0.5 * self.dof);
        let stretch = (self.dof / chi2).sqrt();
        linalg::mul_lower(&self.chol, d, &z)
            .iter()
            .zip(&self.mean)
            .map(|(step, m)| m + stretch * step)
            .collect()
    }
}

/// Bridge estimate of the log mass behind the draws of `half`, against the reference fitted to
/// those of `fitted`. Half of each chain was dropped up to `cuts` times.
#[allow(clippy::cast_precision_loss)]
fn bridge(
    fitted: &Half<'_>,
    half: &Half<'_>,
    d: usize,
    n_basins: usize,
    cuts: u32,
    log_density: &mut impl FnMut(&[f64]) -> f64,
    rng: &mut Substream,
) -> Option<LogMass> {
    let reference = Reference::fit(fitted, d)?;
    // `ln r`, by chain.
    let log_ratios = |half: &Half<'_>| -> Vec<Vec<f64>> {
        half.draws
            .iter()
            .zip(&half.log_density)
            .filter(|(xs, _)| !xs.is_empty())
            .map(|(xs, lps)| {
                xs.iter()
                    .zip(*lps)
                    .map(|(x, lp)| lp - reference.log_density(x))
                    .collect()
            })
            .collect()
    };
    let own = log_ratios(half);
    let n = half.len();
    let of_reference: Vec<f64> = (0..REFERENCE_DRAWS * n)
        .map(|_| {
            let y = reference.draw(rng);
            let lp = log_density(&y);
            if lp.is_finite() {
                lp - reference.log_density(&y)
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let pooled: Vec<f64> = own.iter().flatten().copied().collect();

    // The variance is least at `c = Z n_q / n_p`, a contraction in `ln c`.
    let balance = (REFERENCE_DRAWS as f64).ln();
    let mean_q = |c: f64| log_mean_logistic(of_reference.iter().map(|r| r - c));
    let mean_p = |c: f64| log_mean_logistic(pooled.iter().map(|r| c - r));
    let mut c = median(pooled.clone())? + balance;
    for _ in 0..200 {
        let next = c + mean_q(c) - mean_p(c) + balance;
        if !next.is_finite() {
            return None;
        }
        let done = (next - c).abs() < 1e-8;
        c = next;
        if done {
            break;
        }
    }

    // The best of the lower bounds counts, over all basins and both halves, so each may fail
    // with only a share of the probability. Of the upper ones the worse half counts.
    let value = c + mean_q(c) - mean_p(c);
    let level = ((4 * n_basins) as f64 / WRONG_DROP_PROBABILITY).ln();
    let lower = last_before(value, -1.0, |z| log_e_total(&of_reference, z) < level);
    // The draws themselves told how many to drop. Failing for the window that they chose takes
    // failing for one of all possible windows. These share the probability, `k` cuts with a weight
    // of `(1 - CUT) CUT^k` (`selected_window_evidence`, `geometric_levels_le`).
    let share = (1.0 - CUT).ln() + f64::from(cuts) * CUT.ln();
    let level = (2.0 / WRONG_DROP_PROBABILITY).ln() - share;
    let effective = own
        .iter()
        .map(|rs| effective_draws(rs))
        .fold(f64::INFINITY, f64::min);
    let upper = last_before(value, 1.0, |z| {
        log_e_basin(&of_reference, &own, effective, z) < level
    });
    Some(LogMass {
        value,
        lower,
        upper,
    })
}

/// Evidence against `ln Z <= z` for the mass `Z` of the whole posterior, given `ln r` at draws
/// from the reference: the log of `mean_t Π_i (1 − t + t r_i / exp(z))`.
///
/// `E_q[r] = Z`, so every product is at most one on average if `Z <= exp(z)`. This is a bet on
/// `r` exceeding `exp(z)`, with a stake `t`; the mean over stakes spares the choice of one.
/// Decreases in `z`.
fn log_e_total(of_reference: &[f64], z: f64) -> f64 {
    const N_STAKES: i32 = 10;
    let evidence: Vec<f64> = (1..=N_STAKES)
        .map(|k| {
            let stake = f64::from(-k).exp2();
            let (keep, stake) = ((-stake).ln_1p(), stake.ln());
            of_reference
                .iter()
                .map(|r| log_add_exp(keep, stake + r - z))
                .sum()
        })
        .collect();
    log_mean_exp(&evidence)
}

/// Evidence against `ln Z >= z` for the mass `Z` of a basin, given `ln r` at draws from the
/// reference and at those of each chain in the basin, which count as `effective` ones each.
///
/// With `s = r / h`, `ln h = z + ln(n_q / effective)`, and `b > 0`, a draw from the reference
/// contributes the factor `(1 + s) / (1 + e^b s)` and one from the basin `(1 + s) / (e^-b + s)`. By
/// the bridge identity, what the one gains on average the other loses, so their product is at most
/// one on average if `Z >= exp(z)`. That holds for at least one of the chains whatever their shares
/// of the basin, so the one with the least evidence counts. All chains have to share `effective`,
/// or `h` would differ and the last step fail. The mean over `b` spares the choice of one.
/// Increases in `z`.
#[allow(clippy::cast_precision_loss)]
fn log_e_basin(of_reference: &[f64], own: &[Vec<f64>], effective: f64, z: f64) -> f64 {
    const TILTS: [f64; 7] = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
    let log_h = z + (of_reference.len() as f64 / effective).ln();
    let evidence = TILTS.map(|b| {
        let of_reference: f64 = of_reference
            .iter()
            .map(|r| r - log_h)
            .map(|s| log_add_exp(0.0, s) - log_add_exp(0.0, s + b))
            .sum();
        let of_chains = own.iter().map(|rs| {
            let sum: f64 = rs
                .iter()
                .map(|r| r - log_h)
                .map(|s| log_add_exp(0.0, s) - log_add_exp(-b, s))
                .sum();
            effective * sum / rs.len() as f64
        });
        of_reference + of_chains.fold(f64::INFINITY, f64::min)
    });
    log_mean_exp(&evidence)
}

/// Where the interval on which `holds` ends in the direction of `sign`, at most a thousandth
/// too far, or infinity if that is not close to `start`.
fn last_before(start: f64, sign: f64, holds: impl Fn(f64) -> bool) -> f64 {
    const PRECISION: f64 = 1e-3;
    const FARTHEST: f64 = 1e4;
    let (mut inside, mut outside) = (start, start);
    let mut step = 1.0;
    // `start` is an estimate, and may lie past the end itself.
    let back = !holds(start);
    while step <= FARTHEST {
        if back {
            inside -= sign * step;
            if holds(inside) {
                break;
            }
            outside = inside;
        } else {
            outside += sign * step;
            if !holds(outside) {
                break;
            }
            inside = outside;
        }
        step *= 2.0;
    }
    if step > FARTHEST {
        return sign * f64::INFINITY;
    }
    // Neighbouring numbers are further apart than that if they are huge.
    let precision = PRECISION.max(1e-12 * outside.abs());
    while (outside - inside).abs() > precision {
        let middle = f64::midpoint(inside, outside);
        if holds(middle) {
            inside = middle;
        } else {
            outside = middle;
        }
    }
    outside
}

/// `ln` of the mean of `exp(x)`.
#[allow(clippy::cast_precision_loss)]
fn log_mean_exp(xs: &[f64]) -> f64 {
    log_sum_exp(xs.iter().copied()) - (xs.len() as f64).ln()
}

/// `ln` of the mean of `1 / (1 + exp(−x))`.
#[allow(clippy::cast_precision_loss)]
fn log_mean_logistic(xs: impl ExactSizeIterator<Item = f64>) -> f64 {
    let n = xs.len() as f64;
    log_sum_exp(xs.map(|x| -log_add_exp(0.0, -x))) - n.ln()
}

fn log_add_exp(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    if lo == f64::NEG_INFINITY {
        hi
    } else {
        hi + (lo - hi).exp().ln_1p()
    }
}

fn log_sum_exp(xs: impl Iterator<Item = f64>) -> f64 {
    xs.fold(f64::NEG_INFINITY, log_add_exp)
}

/// Which basins provably hold a negligible share of the mass of the posterior, by the best lower
/// bound on it.
pub(crate) fn negligible(masses: &[Option<LogMass>]) -> Vec<bool> {
    // Milli-nats that allow for rounding when bounds become integers.
    const ROUNDING: u32 = 1;
    let whole = masses
        .iter()
        .flatten()
        .fold(f64::NEG_INFINITY, |best, m| best.max(m.lower));
    masses
        .iter()
        .map(|mass| {
            mass.is_some_and(|m| {
                let gap = saturate((whole - m.upper) * 1e3);
                basin_evidence_excludes(gap, ROUNDING, saturate(NEGLIGIBLE_GAP_NATS * 1e3)) == 1
            })
        })
        .collect()
}

/// Which basins need more draws before it is settled which ones to drop. `masses` are those of
/// the basins that remain, so none is proven negligible.
///
/// Each is compared with the one of the largest lower bound. What separates their estimated gap
/// from the threshold is the slack. If the lighter one seems negligible, more draws may prove
/// it. If it seems to matter, both masses are needed to spread the chains, and the pair is settled
/// once the errors add up to less than the slack. A basin needs draws unless its own error
/// is below half of the slack, so an unsettled pair has at least one that does, and a basin that
/// is already known well enough is left alone.
pub(crate) fn needs_draws(masses: &[Option<LogMass>]) -> Vec<bool> {
    if masses.len() < 2 {
        return vec![false; masses.len()];
    }
    let mut needs: Vec<bool> = masses.iter().map(Option::is_none).collect();
    let weighed: Vec<(usize, LogMass)> = masses
        .iter()
        .enumerate()
        .filter_map(|(i, m)| m.map(|m| (i, m)))
        .collect();
    let Some(best) = weighed
        .iter()
        .max_by(|(_, a), (_, b)| a.lower.total_cmp(&b.lower))
    else {
        return needs;
    };
    for other in weighed.iter().filter(|(i, _)| *i != best.0) {
        let slack = (best.1.value - other.1.value).abs() - NEGLIGIBLE_GAP_NATS;
        let errors = [best, other].map(|(i, m)| {
            // An estimate can be off by as much as the bounds are apart. A lower bound that
            // exceeds it is due to the mass of other basins.
            let low = if slack > 0.0 {
                m.lower.min(m.value)
            } else {
                m.value
            };
            (*i, m.upper - low)
        });
        if slack > 0.0 || errors[0].1 + errors[1].1 >= -slack {
            for (i, error) in errors {
                needs[i] |= error >= 0.5 * slack.abs();
            }
        }
    }
    needs
}

/// Round down into the range of `u32`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn saturate(x: f64) -> u32 {
    x as u32
}

/// Assign `n_chains` chains to basins in proportion to their mass, by systematic resampling
/// with offset `u` in `(0, 1)`: basin `i` with share `w_i` gets `n w_i` chains, rounded up or
/// down so that the expected number is exact. Basins without a mass get none.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn assign_chains(masses: &[Option<LogMass>], n_chains: usize, u: f64) -> Vec<usize> {
    let total = log_sum_exp(masses.iter().flatten().map(|m| m.value));
    let mut assigned = Vec::with_capacity(n_chains);
    let mut cumulative = 0.0;
    let mut last = None;
    for (i, m) in masses.iter().enumerate() {
        let Some(m) = m else { continue };
        cumulative += (m.value - total).exp() * n_chains as f64;
        while assigned.len() < n_chains && (assigned.len() as f64) + u < cumulative {
            assigned.push(i);
        }
        if last.is_none_or(|(_, best)| m.value > best) {
            last = Some((i, m.value));
        }
    }
    // Rounding may leave the last chain unassigned.
    if let Some((heaviest, _)) = last {
        assigned.resize(n_chains, heaviest);
    }
    assigned
}

/// Group chains that explore the same basin, so that they are weighed together. Returns the
/// group of each chain, numbered in order of appearance.
///
/// Two chains belong together if no barrier separates them ([`path_height`]) and their draws
/// look like draws from one law ([`same_level`]). The first does not imply the second: a
/// chain on its way up a slope, or stuck on a shoulder, has a clear path to the peak, and to
/// others. Taken together with chains that have arrived it would spoil their estimate, and
/// widen the bounds of [`log_mass`] until they decide nothing.
///
/// So chains are placed from the highest to the lowest, and each joins one group at most.
/// This errs on the side of splitting a basin, which costs draws but is otherwise harmless:
/// its parts weigh alike, and none is dropped on account of another.
pub(crate) fn group_chains(
    chains: &[Chain<'_>],
    mut log_density: impl FnMut(&[f64]) -> f64,
) -> Vec<usize> {
    let centres: Vec<Vec<f64>> = chains.iter().map(|c| centre(c.draws)).collect();
    let heights: Vec<f64> = centres.iter().map(|c| log_density(c)).collect();
    let mut order: Vec<usize> = (0..chains.len()).collect();
    order.sort_by(|&i, &j| heights[j].total_cmp(&heights[i]));
    // Every group is named after its highest chain.
    let mut group: Vec<usize> = (0..chains.len()).collect();
    for (rank, &i) in order.iter().enumerate() {
        let mut best = f64::NEG_INFINITY;
        for &j in &order[..rank] {
            if !same_level(chains[i].levels, chains[group[j]].levels) {
                continue;
            }
            let floor = heights[i] - CONNECTED_DROP_NATS;
            if let Some(height) = path_height(&centres[i], &centres[j], floor, &mut log_density)
                && height > best
            {
                best = height;
                group[i] = group[j];
            }
        }
    }
    let mut seen: Vec<usize> = Vec::new();
    group
        .iter()
        .map(|g| {
            seen.iter().position(|s| s == g).unwrap_or_else(|| {
                seen.push(*g);
                seen.len() - 1
            })
        })
        .collect()
}

/// For each chain, the symmetry of the density that moves it into the same copy as the others,
/// `None` where it can stay.
pub(crate) fn align_chains(
    chains: &[&[Vec<f64>]],
    symmetry: &CoordinateSymmetry,
    log_density: impl FnMut(&[f64]) -> f64,
) -> Vec<Option<SignedPermutation>> {
    let centres = chains.iter().map(|c| centre(c)).collect();
    place(centres, symmetry, false, log_density).0
}

/// For each point, the first point that a symmetry moves into the same basin: itself, unless it
/// lies in another copy of the basin of an earlier one.
pub(crate) fn first_copies(
    points: Vec<Vec<f64>>,
    symmetry: &CoordinateSymmetry,
    log_density: impl FnMut(&[f64]) -> f64,
) -> Vec<usize> {
    let (_, basin) = place(points, symmetry, true, log_density);
    basin
        .iter()
        .map(|b| basin.iter().position(|other| other == b).unwrap_or(*b))
        .collect()
}

/// For each point, the symmetry that moves it into the same copy as the others, and which point
/// stands for the basin that it is in then.
///
/// Points are placed from the highest to the lowest. Each moves next to a point placed before it
/// that no barrier then separates from it ([`path_height`]), and failing that, as close to the
/// highest point as it gets. With `copies_only`, points of one basin are not joined unless
/// different symmetries moved them there.
fn place(
    mut centres: Vec<Vec<f64>>,
    symmetry: &CoordinateSymmetry,
    copies_only: bool,
    mut log_density: impl FnMut(&[f64]) -> f64,
) -> (Vec<Option<SignedPermutation>>, Vec<usize>) {
    let n = centres.len();
    let heights: Vec<f64> = centres.iter().map(|c| log_density(c)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| heights[j].total_cmp(&heights[i]));
    let mut moves: Vec<Option<SignedPermutation>> = vec![None; n];
    let mut stands_for: Vec<usize> = (0..n).collect();
    // One point of each basin found so far.
    let mut found: Vec<usize> = Vec::new();
    for &i in &order {
        let floor = heights[i] - CONNECTED_DROP_NATS;
        let mut nearest = None;
        let mut joined = false;
        for &j in &found {
            let step = symmetry.align(&centres[i], &centres[j]);
            let moved = step
                .as_ref()
                .map_or_else(|| centres[i].clone(), |g| g.apply(&centres[i]));
            joined = (step != moves[j] || !copies_only)
                && path_height(&moved, &centres[j], floor, &mut log_density).is_some();
            if joined || nearest.is_none() {
                nearest = Some((step, moved));
            }
            if joined {
                stands_for[i] = j;
                break;
            }
        }
        if !joined {
            found.push(i);
        }
        if let Some((step, moved)) = nearest {
            moves[i] = step;
            centres[i] = moved;
        }
    }
    (moves, stands_for)
}

/// Whether `g` leaves the basin around `at` in place: no barrier separates it from its image.
pub(crate) fn keeps_basin(
    g: &SignedPermutation,
    at: &[f64],
    mut log_density: impl FnMut(&[f64]) -> f64,
) -> bool {
    let image = g.apply(at);
    if image == at {
        return true;
    }
    let floor = log_density(at) - CONNECTED_DROP_NATS;
    path_height(at, &image, floor, &mut log_density).is_some()
}

/// Mean log-density along the straight line from `a` to `b`, if it stays above `floor`.
///
/// To be used between the mean positions of chains rather than single draws. In `d` dimensions
/// the line between two draws gains about `d / 4` nats from averaging, which would hide
/// barriers.
#[allow(clippy::cast_precision_loss)]
fn path_height(
    a: &[f64],
    b: &[f64],
    floor: f64,
    log_density: &mut impl FnMut(&[f64]) -> f64,
) -> Option<f64> {
    const INTERIOR_POINTS: usize = 7;
    let mut mean = 0.0;
    for k in 1..=INTERIOR_POINTS {
        let t = k as f64 / (INTERIOR_POINTS + 1) as f64;
        let x: Vec<f64> = a.iter().zip(b).map(|(a, b)| a + t * (b - a)).collect();
        let height = log_density(&x);
        if !(floor.is_finite() && height >= floor) {
            return None;
        }
        mean += height / INTERIOR_POINTS as f64;
    }
    Some(mean)
}

/// Whether two chains move at the same level of log-density, as chains of one law do. The
/// share of each that lies above their common median is then a half on average. It must not be
/// all or nothing, and not further from a half than chance allows for the effective number of
/// draws, by the Chernoff bound `P(kl(share, 1/2) >= t) <= 2 exp(−n t)`.
#[allow(clippy::cast_precision_loss)]
fn same_level(a: &[f64], b: &[f64]) -> bool {
    let Some(median) = median(a.iter().chain(b).copied().collect()) else {
        return false;
    };
    [a, b].into_iter().all(|levels| {
        let count = |side: fn(&f64, &f64) -> bool| -> f64 {
            levels.iter().filter(|v| side(v, &median)).count() as f64
        };
        let (above, below) = (count(f64::gt), count(f64::lt));
        let above = (0.5 + 0.5 * (above - below) / levels.len() as f64).clamp(0.0, 1.0);
        let divergence =
            std::f64::consts::LN_2 + above * above.ln() + (1.0 - above) * (1.0 - above).ln();
        above > 0.0
            && above < 1.0
            && effective_draws(levels) * divergence <= (2.0 / FALSE_SPLIT_PROBABILITY).ln()
    })
}

/// Index of the draw from which a chain has settled, and the number of halves dropped to get there,
/// given the log-density of each of its draws:
/// the older half is dropped for as long as the two halves do not move at the [`same_level`].
///
/// A chain that starts far out drags its way there along. The mean of its draws then lies in no
/// basin at all, and [`group_chains`] sees no barrier between it and any other chain. Enough draws
/// are kept to weigh a basin in `d` dimensions, so a chain that never settles is still judged by
/// its end.
///
/// The draws decide which of them count, so [`log_mass`] asks for more evidence with every half
/// that is dropped.
pub(crate) fn settled_from(levels: &[f64], d: usize) -> (usize, u32) {
    // Each half of what is left has to fit a reference density.
    let least = MIN_SETTLED.max(2 * (d + 2));
    let (mut from, mut cuts) = (0, 0);
    loop {
        let rest = &levels[from..];
        let half = rest.len() / 2;
        if half < least || same_level(&rest[..half], &rest[half..]) {
            return (from, cuts);
        }
        from += half;
        cuts += 1;
    }
}

/// Median, or `None` if there are no values or some are not finite.
fn median(mut xs: Vec<f64>) -> Option<f64> {
    if xs.is_empty() || !xs.iter().all(|x| x.is_finite()) {
        return None;
    }
    xs.sort_by(f64::total_cmp);
    Some(f64::midpoint(xs[(xs.len() - 1) / 2], xs[xs.len() / 2]))
}

/// Effective number of draws of a chain, at least one.
#[allow(clippy::cast_precision_loss)]
fn effective_draws(chain: &[f64]) -> f64 {
    let effective = bulk_tail_ess(&[chain]).ess_bulk;
    if effective.is_finite() {
        effective.clamp(1.0, chain.len() as f64)
    } else {
        1.0
    }
}

/// Mean position of a chain's draws.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn centre(draws: &[Vec<f64>]) -> Vec<f64> {
    let n = draws.len() as f64;
    let mut mean = vec![0.0; draws.first().map_or(0, Vec::len)];
    for x in draws {
        for (m, v) in mean.iter_mut().zip(x) {
            *m += v / n;
        }
    }
    mean
}
