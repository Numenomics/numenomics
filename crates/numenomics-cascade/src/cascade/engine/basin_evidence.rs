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

use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_core::simd;
use numenomics_core::special::{digamma, lgamma, log_add_exp, log_sigmoid, log_sum_exp};
use numenomics_core::stats;
use numenomics_diag::ess::bulk_ess;
use numenomics_kernels::basin_evidence::basin_evidence_excludes;

use super::coordinate_symmetry::{CoordinateSymmetry, SignedPermutation};
use super::integral_estimate::checked_bridge_log_ratio;
use crate::linalg;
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

/// Parallel variant of [`log_mass`] for `Sync` target closures: evaluates both reference draws
/// and `log_density` inside [`crate::par::par_map`] with per-draw counter-based substreams,
/// producing bit-identical results to [`log_mass`].
#[allow(dead_code)]
pub(crate) fn log_mass_par(
    chains: &[Chain<'_>],
    n_basins: usize,
    log_density: impl Fn(&[f64]) -> f64 + Sync,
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
    let a = bridge_par(&first, &second, d, n_basins, cuts, &log_density, rng)?;
    let b = bridge_par(&second, &first, d, n_basins, cuts, &log_density, rng)?;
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
                let ci = centred[i];
                simd::axpy(&mut chol[i * d..=i * d + i], ci, &centred[..=i]);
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
        numenomics_ir::linalg::cholesky_f64(&mut chol, d).ok()?;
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

    #[cfg(test)]
    #[allow(clippy::cast_precision_loss)]
    fn log_density(&self, x: &[f64]) -> f64 {
        let mut z = vec![0.0_f64; self.mean.len()];
        self.log_density_with_buf(x, &mut z)
    }

    #[allow(clippy::cast_precision_loss)]
    fn log_density_with_buf(&self, x: &[f64], z: &mut [f64]) -> f64 {
        let d = self.mean.len();
        for ((zi, &xi), &mi) in z.iter_mut().zip(x).zip(&self.mean) {
            *zi = xi - mi;
        }
        linalg::solve_lower(&self.chol, d, z);
        let r2 = simd::dot(z, z);
        self.log_norm - 0.5 * (self.dof + d as f64) * (r2 / self.dof).ln_1p()
    }

    /// Draw `y = mean + stretch * L z` into `y_out` (using scratch `z_buf`) together with its
    /// exact `log_density(y)` without an `O(d^2)` triangular solve (`||L^{-1}(y - mean)||^2 =
    /// stretch^2 * ||z||^2`; `Cascade.Bridges.BudgetLeaseAndPathfinder.studentT_log_density_zero_solve`).
    #[allow(clippy::cast_precision_loss)]
    fn draw_with_log_density_into(
        &self,
        rng: &mut Substream,
        z_buf: &mut [f64],
        y_out: &mut [f64],
    ) -> f64 {
        let d = self.mean.len();
        rng.fill_normal_f64(z_buf);
        let z2 = simd::dot(z_buf, z_buf);
        let chi2 = 2.0 * sampling::gamma(rng, 0.5 * self.dof);
        let stretch = (self.dof / chi2).sqrt();
        linalg::mul_lower_into(&self.chol, d, z_buf, y_out);
        for (yi, m) in y_out.iter_mut().zip(&self.mean) {
            *yi = m + stretch * *yi;
        }
        let r2 = (stretch * stretch) * z2;
        self.log_norm - 0.5 * (self.dof + d as f64) * (r2 / self.dof).ln_1p()
    }

    #[cfg(test)]
    fn draw_with_log_density(&self, rng: &mut Substream) -> (Vec<f64>, f64) {
        let d = self.mean.len();
        let mut z = vec![0.0_f64; d];
        let mut y = vec![0.0_f64; d];
        let lq = self.draw_with_log_density_into(rng, &mut z, &mut y);
        (y, lq)
    }
}

/// Chunk size for deterministic `par_map` over reference draws so each worker reuses scratch
/// buffers with zero per-draw heap allocation and negligible Rayon scheduling overhead.
const PAR_DRAW_CHUNK: usize = 64;

/// Minimum `count * d` work threshold before spawning Rayon tasks in `basin_evidence`.
const PAR_WORK_THRESHOLD: usize = 16_384;

/// Compute `ln r = lp - reference.log_density(x)` for each chain in `half`, using zero-alloc
/// scratch buffers and deterministic chunked parallelism when work is large enough.
/// Returns `None` if any draw has a non-finite/invalid log-ratio.
fn own_log_ratios(reference: &Reference, half: &Half<'_>) -> Option<Vec<Vec<f64>>> {
    let d = reference.mean.len();
    let total = half.len();
    if total * d < PAR_WORK_THRESHOLD {
        let mut z_buf = vec![0.0_f64; d];
        let mut out = Vec::with_capacity(half.draws.len());
        for (xs, lps) in half.draws.iter().zip(&half.log_density) {
            if xs.is_empty() {
                continue;
            }
            let mut chain_vals = Vec::with_capacity(xs.len());
            for (x, &lp) in xs.iter().zip(*lps) {
                let log_q = reference.log_density_with_buf(x, &mut z_buf);
                chain_vals.push(checked_bridge_log_ratio(lp, log_q).ok()?);
            }
            out.push(chain_vals);
        }
        return Some(out);
    }
    let mut flat_refs: Vec<(&[f64], f64)> = Vec::with_capacity(total);
    let mut chain_lens: Vec<usize> = Vec::with_capacity(half.draws.len());
    for (xs, lps) in half.draws.iter().zip(&half.log_density) {
        if xs.is_empty() {
            continue;
        }
        chain_lens.push(xs.len());
        for (x, &lp) in xs.iter().zip(*lps) {
            flat_refs.push((x.as_slice(), lp));
        }
    }
    let n_chunks = flat_refs.len().div_ceil(PAR_DRAW_CHUNK);
    let chunks: Vec<Option<Vec<f64>>> = crate::par::par_map(n_chunks, |c| {
        let lo = c * PAR_DRAW_CHUNK;
        let hi = (lo + PAR_DRAW_CHUNK).min(flat_refs.len());
        let mut z_buf = vec![0.0_f64; d];
        let mut vals = Vec::with_capacity(hi - lo);
        for &(x, lp) in &flat_refs[lo..hi] {
            let log_q = reference.log_density_with_buf(x, &mut z_buf);
            vals.push(checked_bridge_log_ratio(lp, log_q).ok()?);
        }
        Some(vals)
    });
    let mut flat_ratios = Vec::with_capacity(flat_refs.len());
    for chunk in chunks {
        flat_ratios.extend(chunk?);
    }
    let mut out = Vec::with_capacity(chain_lens.len());
    let mut off = 0;
    for len in chain_lens {
        out.push(flat_ratios[off..off + len].to_vec());
        off += len;
    }
    Some(out)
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
    let own = own_log_ratios(&reference, half)?;
    let n = half.len();
    let n_ref = REFERENCE_DRAWS * n;
    let draw_seed = rng.next_u64();
    let phase_key = Philox4x32::derive_phase_key(draw_seed, PhaseDomain::Pilot);
    // Zero-solve reference draws with reused scratch buffers (zero per-draw heap allocation).
    let mut z_buf = vec![0.0_f64; d];
    let mut y_buf = vec![0.0_f64; d];
    let mut of_reference = Vec::with_capacity(n_ref);
    for k in 0..n_ref {
        let mut sub = Substream::from_phase_key(phase_key, 0, k as u64);
        let log_q = reference.draw_with_log_density_into(&mut sub, &mut z_buf, &mut y_buf);
        let lp = log_density(&y_buf);
        of_reference.push(checked_bridge_log_ratio(lp, log_q).ok()?);
    }
    finish_bridge(own, of_reference, n_basins, cuts)
}

/// Fully parallel bridge for `Sync` target closures: both zero-solve reference drawing and
/// target `log_density` evaluation execute inside chunked [`crate::par::par_map`] with
/// per-chunk scratch buffers, producing bit-identical output to [`bridge`].
#[allow(dead_code, clippy::cast_precision_loss)]
fn bridge_par(
    fitted: &Half<'_>,
    half: &Half<'_>,
    d: usize,
    n_basins: usize,
    cuts: u32,
    log_density: &(impl Fn(&[f64]) -> f64 + Sync),
    rng: &mut Substream,
) -> Option<LogMass> {
    let reference = Reference::fit(fitted, d)?;
    let own = own_log_ratios(&reference, half)?;
    let n = half.len();
    let n_ref = REFERENCE_DRAWS * n;
    let draw_seed = rng.next_u64();
    let phase_key = Philox4x32::derive_phase_key(draw_seed, PhaseDomain::Pilot);
    let of_reference = if n_ref * d < PAR_WORK_THRESHOLD {
        let mut z_buf = vec![0.0_f64; d];
        let mut y_buf = vec![0.0_f64; d];
        let mut out = Vec::with_capacity(n_ref);
        for k in 0..n_ref {
            let mut sub = Substream::from_phase_key(phase_key, 0, k as u64);
            let log_q = reference.draw_with_log_density_into(&mut sub, &mut z_buf, &mut y_buf);
            let lp = log_density(&y_buf);
            out.push(checked_bridge_log_ratio(lp, log_q).ok()?);
        }
        out
    } else {
        let n_chunks = n_ref.div_ceil(PAR_DRAW_CHUNK);
        let chunks: Vec<Option<Vec<f64>>> = crate::par::par_map(n_chunks, |c| {
            let lo = c * PAR_DRAW_CHUNK;
            let hi = (lo + PAR_DRAW_CHUNK).min(n_ref);
            let mut z_buf = vec![0.0_f64; d];
            let mut y_buf = vec![0.0_f64; d];
            let mut vals = Vec::with_capacity(hi - lo);
            for k in lo..hi {
                let mut sub = Substream::from_phase_key(phase_key, 0, k as u64);
                let log_q = reference.draw_with_log_density_into(&mut sub, &mut z_buf, &mut y_buf);
                let lp = log_density(&y_buf);
                vals.push(checked_bridge_log_ratio(lp, log_q).ok()?);
            }
            Some(vals)
        });
        let mut out = Vec::with_capacity(n_ref);
        for chunk in chunks {
            out.extend(chunk?);
        }
        out
    };
    finish_bridge(own, of_reference, n_basins, cuts)
}

#[allow(clippy::cast_precision_loss)]
fn finish_bridge(
    own: Vec<Vec<f64>>,
    of_reference: Vec<f64>,
    n_basins: usize,
    cuts: u32,
) -> Option<LogMass> {
    let pooled: Vec<f64> = own.iter().flatten().copied().collect();

    // The variance is least at `c = Z n_q / n_p`, a contraction in `ln c`.
    let balance = (REFERENCE_DRAWS as f64).ln();
    let mean_q = |c: f64| log_mean_logistic(of_reference.iter().map(|r| r - c));
    let mean_p = |c: f64| log_mean_logistic(pooled.iter().map(|r| c - r));
    let mut c = finite_median(pooled.clone())? + balance;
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
    const N_STAKES: usize = 10;
    let mut evidence = [0.0_f64; N_STAKES];
    let mut keeps = [0.0_f64; N_STAKES];
    let mut log_stakes = [0.0_f64; N_STAKES];
    for k in 0..N_STAKES {
        let stake = f64::from(-((k + 1) as i32)).exp2();
        keeps[k] = (-stake).ln_1p();
        log_stakes[k] = stake.ln();
    }
    for &r in of_reference {
        let rz = r - z;
        for k in 0..N_STAKES {
            evidence[k] += log_add_exp(keeps[k], log_stakes[k] + rz);
        }
    }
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
    let mut ref_sums = [0.0_f64; 7];
    for &r in of_reference {
        let s = r - log_h;
        let l0 = log_add_exp(0.0, s);
        for (acc, &b) in ref_sums.iter_mut().zip(&TILTS) {
            *acc += l0 - log_add_exp(0.0, s + b);
        }
    }
    let mut min_chains = [f64::INFINITY; 7];
    for rs in own {
        let mut chain_sums = [0.0_f64; 7];
        for &r in rs {
            let s = r - log_h;
            let l0 = log_add_exp(0.0, s);
            for (acc, &b) in chain_sums.iter_mut().zip(&TILTS) {
                *acc += l0 - log_add_exp(-b, s);
            }
        }
        let scale = effective / rs.len() as f64;
        for (m, &cs) in min_chains.iter_mut().zip(&chain_sums) {
            *m = m.min(scale * cs);
        }
    }
    let mut evidence = [0.0_f64; 7];
    for ((e, r), c) in evidence.iter_mut().zip(ref_sums).zip(min_chains) {
        *e = r + c;
    }
    log_mean_exp(&evidence)
}

/// Where the interval on which `holds` ends in the direction of `sign`, at most a thousandth
/// too far, or infinity if that is not close to `start`.
///
/// The search horizon `FARTHEST = 1e12` (40 doublings) resolves deep dead traps (e.g. `-4.59e8`
/// nats) to a finite upper bound instead of returning `+inf`, while preserving exact Markov
/// upper-bound validity (`Cascade.Bridges.BudgetLeaseAndPathfinder.cappedUpper_markov_sound`).
fn last_before(start: f64, sign: f64, holds: impl Fn(f64) -> bool) -> f64 {
    const PRECISION: f64 = 1e-3;
    const FARTHEST: f64 = 1e12;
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
    log_sum_exp(xs) - (xs.len() as f64).ln()
}

/// `ln` of the mean of `1 / (1 + exp(−x))`.
#[allow(clippy::cast_precision_loss)]
fn log_mean_logistic(xs: impl ExactSizeIterator<Item = f64>) -> f64 {
    log_mean_exp(&xs.map(log_sigmoid).collect::<Vec<f64>>())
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
    let values: Vec<f64> = masses.iter().flatten().map(|m| m.value).collect();
    let total = log_sum_exp(&values);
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
    // Every group is named after its highest chain, while its level comparison uses its
    // current median-height member so one transient neck excursion does not reject the rest of
    // a funnel basin.
    let mut group: Vec<usize> = (0..chains.len()).collect();
    let mut members: Vec<Vec<usize>> = (0..chains.len()).map(|i| vec![i]).collect();
    for (rank, &i) in order.iter().enumerate() {
        let mut best = f64::NEG_INFINITY;
        for &j in &order[..rank] {
            let g = group[j];
            let rep = members[g][members[g].len() / 2];
            if !same_level_two_sample(chains[i].levels, chains[rep].levels) {
                continue;
            }
            let floor = heights[i] - CONNECTED_DROP_NATS;
            if let Some(height) = path_height(&centres[i], &centres[j], floor, &mut log_density)
                && height > best
            {
                best = height;
                group[i] = g;
            }
        }
        if group[i] != i {
            members[group[i]].push(i);
            members[i].clear();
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

/// Whether two independent chains move at the same level of log-density, using the exact
/// two-sample Mann-Whitney U statistic `p_hat = P(X > Y) + 0.5 P(X = Y)` and McDiarmid's
/// bounded-differences inequality:
/// `P(|p_hat - 1/2| >= eps) <= 2 exp(-2 * n_eff * eps^2)`, where `n_eff = n_a n_b / (n_a + n_b)`.
///
/// Unlike single-sample testing against an unweighted pooled median, `n_eff` is symmetric and
/// bounded above by `min(ess(a), ess(b))`, so a short slow-mixing chain in a funnel neck cannot
/// falsely split a connected basin while a converged straggler on a shoulder is still rejected.
#[allow(clippy::cast_precision_loss)]
fn same_level_two_sample(a: &[f64], b: &[f64]) -> bool {
    if a.is_empty()
        || b.is_empty()
        || !a.iter().all(|v| v.is_finite())
        || !b.iter().all(|v| v.is_finite())
    {
        return false;
    }
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(f64::total_cmp);
    sb.sort_by(f64::total_cmp);
    let mut wins = 0.0_f64;
    let mut lo = 0usize;
    let mut hi = 0usize;
    for &x in &sa {
        while lo < sb.len() && sb[lo] < x {
            lo += 1;
        }
        while hi < sb.len() && sb[hi] <= x {
            hi += 1;
        }
        wins += lo as f64 + 0.5 * (hi - lo) as f64;
    }
    let p_hat = wins / (sa.len() as f64 * sb.len() as f64);
    if !(p_hat > 0.0 && p_hat < 1.0) {
        return false;
    }
    let eps = (p_hat - 0.5).abs();
    let na = effective_draws(a);
    let nb = effective_draws(b);
    let n_eff = (na * nb) / (na + nb);
    2.0 * n_eff * eps * eps <= (2.0 / FALSE_SPLIT_PROBABILITY).ln()
}

/// Whether two chains move at the same level of log-density, as chains of one law do. The
/// share of each that lies above their common median is then a half on average. It must not be
/// all or nothing, and not further from a half than chance allows for the effective number of
/// draws, by the Chernoff bound `P(kl(share, 1/2) >= t) <= 2 exp(−n t)`.
#[allow(clippy::cast_precision_loss)]
fn same_level(a: &[f64], b: &[f64]) -> bool {
    let Some(median) = finite_median(a.iter().chain(b).copied().collect()) else {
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

/// The median, if there are values and all of them are finite.
fn finite_median(mut xs: Vec<f64>) -> Option<f64> {
    stats::median(&mut xs).filter(|_| xs.iter().all(|x| x.is_finite()))
}

/// Effective number of draws of a chain, at least one.
#[allow(clippy::cast_precision_loss)]
fn effective_draws(chain: &[f64]) -> f64 {
    let effective = bulk_ess(&[chain]);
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

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::PhaseDomain;

    fn with_levels<'a>(chains: &[&'a [Vec<f64>]], levels: &'a [Vec<f64>]) -> Vec<Chain<'a>> {
        let chain = |(draws, levels): (&&'a [Vec<f64>], &'a Vec<f64>)| Chain {
            draws,
            levels,
            cuts: 0,
        };
        chains.iter().zip(levels).map(chain).collect()
    }

    fn weigh_chains(
        chains: &[&[Vec<f64>]],
        n_basins: usize,
        mut lp: impl FnMut(&[f64]) -> f64,
        rng: &mut Substream,
    ) -> Option<LogMass> {
        let levels: Vec<Vec<f64>> = (chains.iter())
            .map(|c| c.iter().map(|x| lp(x)).collect())
            .collect();
        log_mass(&with_levels(chains, &levels), n_basins, lp, rng)
    }

    fn group(chains: &[&[Vec<f64>]], lp: impl Fn(&[f64]) -> f64) -> Vec<usize> {
        let levels: Vec<Vec<f64>> = (chains.iter())
            .map(|c| c.iter().map(|x| lp(x)).collect())
            .collect();
        group_chains(&with_levels(chains, &levels), lp)
    }

    fn rng(seed: u64) -> Substream {
        Substream::new(seed, PhaseDomain::Pilot, 0, 0)
    }

    /// Draws of `N(mean, L Lᵀ)`.
    fn gaussian(rng: &mut Substream, n: usize, mean: &[f64], l: &[f64]) -> Vec<Vec<f64>> {
        let d = mean.len();
        (0..n)
            .map(|_| {
                let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                let step = linalg::mul_lower(l, d, &z);
                step.iter().zip(mean).map(|(s, m)| s + m).collect()
            })
            .collect()
    }

    fn gaussian_log_kernel(x: &[f64], mean: &[f64], l: &[f64]) -> f64 {
        let mut z: Vec<f64> = x.iter().zip(mean).map(|(a, b)| a - b).collect();
        linalg::solve_lower(l, mean.len(), &mut z);
        -0.5 * simd::dot(&z, &z)
    }

    #[allow(clippy::cast_precision_loss)]
    fn gaussian_log_mass(l: &[f64], d: usize) -> f64 {
        0.5 * d as f64 * (2.0 * std::f64::consts::PI).ln() + 0.5 * linalg::chol_log_det(l, d)
    }

    fn identity(d: usize, scale: f64) -> Vec<f64> {
        let mut l = vec![0.0; d * d];
        for i in 0..d {
            l[i * d + i] = scale;
        }
        l
    }

    /// Cholesky factor of `I + c 1 1ᵀ`, a ridge along the diagonal of the cube.
    fn ridge(d: usize, c: f64) -> Vec<f64> {
        let mut s = vec![c; d * d];
        for i in 0..d {
            s[i * d + i] += 1.0;
        }
        numenomics_ir::linalg::cholesky_f64(&mut s, d).expect("positive definite");
        s
    }

    fn weigh(draws: &[Vec<f64>], lp: impl FnMut(&[f64]) -> f64, seed: u64) -> LogMass {
        weigh_chains(&[draws], 1, lp, &mut rng(seed)).expect("enough draws")
    }

    #[allow(clippy::unnecessary_wraps)]
    fn known(value: f64, half_width: f64) -> Option<LogMass> {
        Some(LogMass {
            value,
            lower: value - half_width,
            upper: value + half_width,
        })
    }

    #[test]
    fn weighs_gaussians_of_any_shape_within_its_bounds() {
        for (d, l) in [
            (1, identity(1, 3.0)),
            (5, identity(5, 1e-3)),
            (3, ridge(3, 99.0)),
            (20, ridge(20, 1e4)),
            (40, ridge(40, 100.0)),
        ] {
            let mean = vec![2.0; d];
            for seed in 0..5 {
                let draws = gaussian(&mut rng(100 + seed), draws_to_weigh(d, 1), &mean, &l);
                let m = weigh(&draws, |x| gaussian_log_kernel(x, &mean, &l), seed);
                let truth = gaussian_log_mass(&l, d);
                assert!(
                    m.lower <= truth && truth <= m.upper,
                    "d={d}: {m:?} vs {truth}"
                );
                assert!((m.value - truth).abs() < 2.0, "d={d}: {m:?} vs {truth}");
            }
        }
    }

    /// An affine map changes the mass by the log of its determinant and nothing else. The
    /// score that this replaces, median log-density plus the logs of the coordinate scales,
    /// moves by up to tens of nats.
    #[test]
    fn affine_maps_shift_the_mass_by_their_log_determinant() {
        let d = 6;
        let (unit, map) = (identity(d, 1.0), ridge(d, 400.0));
        let origin = vec![0.0; d];
        let draws = gaussian(&mut rng(1), 400, &origin, &unit);
        let mapped: Vec<Vec<f64>> = draws
            .iter()
            .map(|z| linalg::mul_lower(&map, d, z))
            .collect();
        let a = weigh(&draws, |x| gaussian_log_kernel(x, &origin, &unit), 7);
        let b = weigh(&mapped, |x| gaussian_log_kernel(x, &origin, &map), 7);
        let log_det = 0.5 * linalg::chol_log_det(&map, d);
        assert!((b.value - a.value - log_det).abs() < 1e-6);
        assert!((b.upper - a.upper - log_det).abs() < 1e-6);
        assert!((b.lower - a.lower - log_det).abs() < 1e-6);
    }

    #[test]
    fn weighs_heavy_tails_and_curved_basins() {
        let mut r = rng(3);
        // Student t with 4 degrees of freedom in 5 dimensions.
        let d = 5;
        let t4: Vec<Vec<f64>> = (0..400)
            .map(|_| {
                let s = (4.0 / (2.0 * sampling::gamma(&mut r, 2.0))).sqrt();
                (0..d).map(|_| s * r.normal_f64()).collect()
            })
            .collect();
        let m = weigh(&t4, |x| -4.5 * (simd::dot(x, x) / 4.0).ln_1p(), 1);
        let truth = lgamma(2.0) - lgamma(4.5) + 2.5 * (4.0 * std::f64::consts::PI).ln();
        assert!(m.lower <= truth && truth <= m.upper && (m.value - truth).abs() < 0.5);
        // `y ~ N(x², 1)` over `x ~ N(0, 1)`.
        let banana: Vec<Vec<f64>> = (0..400)
            .map(|_| {
                let x = r.normal_f64();
                vec![x, x * x + r.normal_f64()]
            })
            .collect();
        let lp = |v: &[f64]| -0.5 * (v[0] * v[0] + (v[1] - v[0] * v[0]).powi(2));
        let m = weigh(&banana, lp, 1);
        let truth = (2.0 * std::f64::consts::PI).ln();
        assert!(m.lower <= truth && truth <= m.upper && (m.value - truth).abs() < 0.5);
    }

    /// With 25 draws per half in 20 dimensions the reference hardly overlaps the basin, and
    /// the estimate can be off by nats. The bounds must say so.
    #[test]
    fn too_few_draws_make_the_bounds_wide() {
        let d = 20;
        let (origin, l) = (vec![0.0; d], identity(d, 1.0));
        for seed in 0..20 {
            let draws = gaussian(&mut rng(seed), 50, &origin, &l);
            let m = weigh(&draws, |x| gaussian_log_kernel(x, &origin, &l), seed);
            let truth = gaussian_log_mass(&l, d);
            assert!(m.lower <= truth && truth <= m.upper, "{m:?} vs {truth}");
            assert!(m.upper - m.lower > 0.5 * NEGLIGIBLE_GAP_NATS, "{m:?}");
        }
        let draws = gaussian(&mut rng(0), 30, &origin, &l);
        assert_eq!(weigh_chains(&[&draws], 1, |_| 0.0, &mut rng(0)), None);
    }

    #[test]
    fn a_chain_that_has_not_arrived_widens_its_bounds() {
        let d = 10;
        let (origin, l) = (vec![0.0; d], identity(d, 1.0));
        let lp = |x: &[f64]| gaussian_log_kernel(x, &origin, &l);
        let mut drifting = gaussian(&mut rng(5), 300, &origin, &l);
        let settled = weigh(&drifting, lp, 2);
        for (i, x) in drifting.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let away = 12.0 * (-(i as f64) / 60.0).exp();
            x.iter_mut().for_each(|v| *v += away);
        }
        let drifting = weigh(&drifting, lp, 2);
        let truth = gaussian_log_mass(&l, d);
        assert!(
            drifting.lower <= truth && truth <= drifting.upper,
            "{drifting:?}"
        );
        assert!(drifting.upper - drifting.lower > 3.0 * (settled.upper - settled.lower));
    }

    /// Three chains sit in a part that holds `exp(-lead)` of the mass and one in the part that
    /// holds the rest. The estimate follows the majority and is far too low. The bounds must
    /// hold all the same, or the basin would be dropped.
    #[test]
    fn bounds_hold_if_the_chains_sit_in_different_parts() {
        let l = identity(6, 1.0);
        let part = |x: f64| {
            let mut mean = vec![0.0; 6];
            mean[0] = x;
            mean
        };
        let mut misled = 0;
        for lead in [5.0, 20.0, 60.0] {
            let lp = |x: &[f64]| {
                log_add_exp(
                    lead + gaussian_log_kernel(x, &part(-5.0), &l),
                    gaussian_log_kernel(x, &part(5.0), &l),
                )
            };
            let truth = lead + (-lead).exp().ln_1p() + gaussian_log_mass(&l, 6);
            for seed in 0..5 {
                let mut r = rng(40 + seed);
                let chains = [-5.0, 5.0, 5.0, 5.0].map(|x| gaussian(&mut r, 120, &part(x), &l));
                let chains: Vec<&[Vec<f64>]> = chains.iter().map(Vec::as_slice).collect();
                let m = weigh_chains(&chains, 1, lp, &mut rng(seed)).expect("enough draws");
                assert!(m.lower <= truth && truth <= m.upper, "{m:?} vs {truth}");
                misled += usize::from(m.value < truth - 3.0);
            }
        }
        assert!(misled >= 5, "the estimate was misled {misled} times only");
    }

    /// Both are at most one on average at the true mass, so they exceed 20 at most one time in
    /// 20, whatever the overlap. The chains sit in two parts of a basin with shares 0.8 and 0.2.
    #[test]
    fn evidence_rarely_rejects_the_true_mass() {
        const LOG_20: f64 = 2.995_732_273_553_991;
        // `q = N(0, spread²)` and `p = 0.8 N(-shift, 1) + 0.2 N(shift, 1)`, of mass 1.
        for (spread, shift) in [(1.0, 0.5), (0.5, 1.0), (3.0, 3.0)] {
            let log_ratio = |x: f64| {
                let near = |m: f64| -0.5 * (x - m) * (x - m);
                let p = log_add_exp(0.8_f64.ln() + near(-shift), 0.2_f64.ln() + near(shift));
                p + 0.5 * (x / spread).powi(2) + spread.ln()
            };
            let (mut total, mut basin) = (0, 0);
            for seed in 0..1000 {
                let mut r = rng(seed);
                let mut ratios = |n: usize, mean: f64, sd: f64| -> Vec<f64> {
                    (0..n)
                        .map(|_| log_ratio(mean + sd * r.normal_f64()))
                        .collect()
                };
                let of_reference = ratios(80, 0.0, spread);
                let own = [ratios(20, -shift, 1.0), ratios(20, shift, 1.0)];
                let at = |z: f64| {
                    (
                        log_e_total(&of_reference, z),
                        log_e_basin(&of_reference, &own, 20.0, z),
                    )
                };
                let truth = at(0.0);
                total += usize::from(truth.0 > LOG_20);
                basin += usize::from(truth.1 > LOG_20);
                let above = at(0.7);
                assert!(above.0 <= truth.0 && above.1 >= truth.1);
            }
            assert!(total <= 50 && basin <= 50, "{total} and {basin} of 1000");
        }
    }

    #[test]
    fn finds_the_end_of_an_interval_from_either_side() {
        for start in [-40.0, 0.0, 2.9, 3.1, 700.0] {
            let end = last_before(start, 1.0, |z| z < 3.0);
            assert!((3.0..3.001).contains(&end), "{end}");
            let end = last_before(start, -1.0, |z| z > 3.0);
            assert!(end > 2.999 && end <= 3.0, "{end}");
        }
        assert_eq!(last_before(0.0, 1.0, |_| true), f64::INFINITY);
        assert_eq!(last_before(0.0, -1.0, |_| false), f64::NEG_INFINITY);
    }

    /// Against the values of an independent implementation (SciPy), itself checked by
    /// simulation.
    #[test]
    fn predictive_divergence_matches_reference_values() {
        for (d, n, kl) in [
            (5, 24, 0.48),
            (42, 80, 9.41),
            (42, 256, 2.07),
            (80, 160, 16.03),
        ] {
            let got = predictive_divergence(n, d);
            assert!((got - kl).abs() < 0.006, "d={d} n={n}: {got} vs {kl}");
        }
        assert!(draws_to_weigh(80, 1) > 2 * draws_to_weigh(40, 1));
    }

    #[test]
    fn drops_only_what_is_provably_negligible() {
        // A gap of 20 nats is proven to exceed 15 with errors of 2 + 2, not with 3 + 3.
        assert_eq!(
            negligible(&[known(0.0, 2.0), known(-20.0, 2.0)]),
            [false, true]
        );
        assert_eq!(
            negligible(&[known(0.0, 3.0), known(-20.0, 3.0)]),
            [false, false]
        );
        // An unweighed basin stays, and so does one with infinite bounds.
        let wide = Some(LogMass {
            value: -500.0,
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
        });
        assert_eq!(
            negligible(&[known(0.0, 0.1), None, wide]),
            [false, false, false]
        );
        // A large but uncertain mass does not displace a certain one.
        assert_eq!(
            negligible(&[known(40.0, 60.0), known(0.0, 0.1), known(-30.0, 0.1)]),
            [false, false, true]
        );
        assert_eq!(negligible(&[None, None]), [false, false]);
    }

    #[test]
    fn asks_for_draws_only_where_they_can_settle_a_pair() {
        let two =
            |gap: f64, best: f64, other: f64| needs_draws(&[known(0.0, best), known(-gap, other)]);
        // Both matter, or one is about to be dropped.
        assert_eq!(two(3.0, 1.0, 1.0), [false, false]);
        assert_eq!(two(30.0, 1.0, 1.0), [false, false]);
        // Undecided: both, or only the one that is known badly.
        assert_eq!(two(14.0, 1.0, 1.0), [true, true]);
        assert_eq!(two(25.0, 1.0, 40.0), [false, true]);
        assert_eq!(two(25.0, 40.0, 1.0), [true, false]);
        assert_eq!(needs_draws(&[known(0.0, 0.1), None]), [false, true]);
        assert_eq!(needs_draws(&[None, None]), [true, true]);
        assert_eq!(needs_draws(&[None]), [false]);
        // An undecided pair always asks for something.
        for gap in 0..60 {
            for (a, b) in [(0.5, 20.0), (5.0, 5.0), (20.0, 0.5)] {
                let m = [known(0.0, a), known(-f64::from(gap), b)];
                let matters = f64::from(gap) + a + b < NEGLIGIBLE_GAP_NATS;
                if !matters && !negligible(&m)[1] {
                    assert!(needs_draws(&m).contains(&true), "gap {gap}, {a}, {b}");
                }
            }
        }
    }

    #[test]
    fn assigns_chains_in_proportion_to_mass() {
        let half = known(0.0, 0.1);
        for u in [0.01, 0.3, 0.99] {
            assert_eq!(assign_chains(&[half, None, half], 4, u), [0, 0, 2, 2]);
            assert_eq!(assign_chains(&[known(-40.0, 0.1), half], 3, u), [1, 1, 1]);
        }
        // Three quarters of the mass get three chains of four in the mean.
        let masses = [known(3.0_f64.ln(), 0.1), known(0.0, 0.1)];
        let first = |u| {
            assign_chains(&masses, 4, u)
                .iter()
                .filter(|b| **b == 0)
                .count()
        };
        assert_eq!(
            (0..100)
                .map(|k| first((f64::from(k) + 0.5) / 100.0))
                .sum::<usize>(),
            300
        );
        assert_eq!(assign_chains(&[None], 4, 0.5), [0_usize; 0]);
    }

    #[test]
    fn groups_chains_that_share_a_basin_and_have_arrived() {
        // Two unit Gaussians 8 apart in 30 dimensions.
        let d = 30;
        let lp = |x: &[f64]| {
            let rest = simd::dot(&x[1..], &x[1..]);
            let near = |m: f64| -0.5 * ((x[0] - m).powi(2) + rest);
            log_add_exp(near(-4.0), near(4.0))
        };
        let mut r = rng(8);
        let mut around = |x0: f64, x1: f64| {
            let mut mean = vec![0.0; d];
            (mean[0], mean[1]) = (x0, x1);
            gaussian(&mut r, 60, &mean, &identity(d, 1.0))
        };
        // The straggler sees a clear path to both peaks. It joins neither, nor does it join
        // them to each other.
        let (left, right, straggler) = (around(-4.0, 0.0), around(4.0, 0.0), around(0.1, 9.0));
        let again = around(-4.0, 0.0);
        let to_peak = |a: &[Vec<f64>], b: &[Vec<f64>]| {
            path_height(&centre(a), &centre(b), lp(&centre(a)) - 1.0, &mut { lp })
        };
        assert!(to_peak(&straggler, &left).is_some() && to_peak(&straggler, &right).is_some());
        assert!(to_peak(&left, &right).is_none());
        assert_eq!(
            group(&[&straggler, &left, &right, &again], lp),
            [0, 1, 2, 1]
        );
        assert_eq!(group(&[&left, &right], |_| 0.0), [0, 0]);
        assert_eq!(group(&[], lp), [0_usize; 0]);
    }

    #[test]
    fn a_chain_drops_its_burn_in_and_nothing_else() {
        let mut r = rng(5);
        let mut chain = |climb: usize, n: usize| -> Vec<f64> {
            (0..n)
                .map(|i| r.normal_f64() - 0.5 * climb.saturating_sub(i) as f64)
                .collect()
        };
        // A stationary chain loses draws no more often than two chains of one law are split.
        let kept = (0..200)
            .filter(|_| settled_from(&chain(0, 200), 2) == (0, 0))
            .count();
        assert!(kept >= 180, "{kept} of 200");
        for _ in 0..20 {
            let (from, _) = settled_from(&chain(100, 400), 2);
            assert!((100..=300).contains(&from), "{from}");
        }
        // One that never settles is left with its end.
        let rising: Vec<f64> = (0..400).map(f64::from).collect();
        let left = rising.len() - settled_from(&rising, 2).0;
        assert!((MIN_SETTLED..=2 * MIN_SETTLED).contains(&left), "{left}");
        assert!(rising.len() - settled_from(&rising, 50).0 >= 104);
        assert_eq!(settled_from(&[], 2), (0, 0));
    }

    #[test]
    fn chains_of_one_law_move_at_the_same_level() {
        let mut r = rng(4);
        let mut level =
            |mean: f64| -> Vec<f64> { (0..55).map(|_| mean + r.normal_f64()).collect() };
        let same = (0..200)
            .filter(|_| same_level(&level(0.0), &level(0.0)))
            .count();
        assert!(same >= 180, "{same} of 200");
        let apart = (0..200)
            .filter(|_| same_level(&level(0.0), &level(2.0)))
            .count();
        assert!(apart <= 20, "{apart} of 200");
        assert!(!same_level(&level(0.0), &level(9.0)));
        assert!(!same_level(&[], &level(0.0)));
    }

    #[test]
    fn draw_with_log_density_matches_solve_lower_to_machine_precision() {
        for (d, l) in [
            (1, identity(1, 2.5)),
            (8, ridge(8, 100.0)),
            (25, ridge(25, 1e3)),
        ] {
            let mean: Vec<f64> = (0..d).map(|i| -1.5 + 0.3 * i as f64).collect();
            let draws = gaussian(&mut rng(77 + d as u64), d + 20, &mean, &l);
            let levels = vec![0.0; draws.len()];
            let half = Half {
                draws: vec![&draws],
                log_density: vec![&levels],
            };
            let reference = Reference::fit(&half, d).expect("fit reference");
            let mut r = rng(999 + d as u64);
            for _ in 0..32 {
                let (y, fast_lq) = reference.draw_with_log_density(&mut r);
                let ref_lq = reference.log_density(&y);
                assert!(
                    (fast_lq - ref_lq).abs() < 1e-12 * (1.0 + ref_lq.abs()),
                    "d={d}: fast={fast_lq} vs ref={ref_lq}"
                );
            }
        }
    }

    #[test]
    fn deep_dead_trap_resolves_finite_upper_and_is_excluded() {
        // Reproduce a deep -1e8-nat dead trap where the old `FARTHEST = 1e4` returned `+inf`.
        let u = last_before(0.0, 1.0, |z| z < 4.59e8);
        assert!(
            u.is_finite() && (u - 4.59e8).abs() <= 1e-3 * 4.59e8,
            "expected finite upper near 4.59e8, got {u}"
        );
        let l_deep = last_before(0.0, -1.0, |z| z > -4.59e8);
        assert!(
            l_deep.is_finite() && (l_deep + 4.59e8).abs() <= 1e-3 * 4.59e8,
            "expected finite lower near -4.59e8, got {l_deep}"
        );

        // End-to-end basin exclusion: a genuine basin at log-mass ~ 0 vs a deep dead trap
        // shifted by -1e8 nats MUST be weighed with finite upper bound and excluded.
        // Separate by 20_000.0 > sqrt(2 * 1e8) ≈ 14_142.14 so the trap component genuinely
        // dominates its entire sampled neighborhood (rather than being swamped by the main tail).
        let d = 4;
        let l = identity(d, 1.0);
        let main_mean = vec![0.0; d];
        let trap_mean = vec![20_000.0, 0.0, 0.0, 0.0];
        let lp = |x: &[f64]| {
            let main_lp = gaussian_log_kernel(x, &main_mean, &l);
            let trap_lp = -1e8 + gaussian_log_kernel(x, &trap_mean, &l);
            log_add_exp(main_lp, trap_lp)
        };
        let main_draws = gaussian(&mut rng(11), 160, &main_mean, &l);
        let trap_draws = gaussian(&mut rng(12), 160, &trap_mean, &l);
        for x in &trap_draws {
            let main_lp = gaussian_log_kernel(x, &main_mean, &l);
            let trap_lp = -1e8 + gaussian_log_kernel(x, &trap_mean, &l);
            assert!(
                trap_lp > main_lp + 1e7,
                "trap component must dominate its sampled neighborhood: trap={trap_lp}, main={main_lp}"
            );
        }
        let main_m = weigh(&main_draws, lp, 21);
        let trap_m = weigh(&trap_draws, lp, 22);
        assert!(
            trap_m.value < -5e7,
            "deep dead trap value should reflect -1e8 trap scale, got {trap_m:?}"
        );
        assert!(
            trap_m.upper.is_finite(),
            "deep dead trap reported infinite upper bound: {trap_m:?}"
        );
        assert_eq!(
            negligible(&[Some(main_m), Some(trap_m)]),
            [false, true],
            "deep dead trap was not excluded: main={main_m:?}, trap={trap_m:?}"
        );
    }

    #[test]
    fn invalid_reference_evaluations_return_none_instead_of_zero_mass() {
        let d = 4;
        let l = identity(d, 1.0);
        let mean = vec![0.0; d];
        let draws = gaussian(&mut rng(71), 80, &mean, &l);
        let levels: Vec<f64> = draws
            .iter()
            .map(|x| gaussian_log_kernel(x, &mean, &l))
            .collect();
        let chains = [Chain {
            draws: &draws,
            levels: &levels,
            cuts: 0,
        }];

        // Invalid `NaN` and `+inf` target evaluations on reference draws must yield `None`
        // (unweighable basin -> never dropped) in both serial and parallel paths (below and
        // above `PAR_WORK_THRESHOLD`).
        for bad_val in [f64::NAN, f64::INFINITY] {
            let bad_lp = |x: &[f64]| {
                if x[0] > 0.0 {
                    bad_val
                } else {
                    gaussian_log_kernel(x, &mean, &l)
                }
            };
            assert!(
                log_mass(&chains, 2, bad_lp, &mut rng(72)).is_none(),
                "serial log_mass accepted bad reference eval {bad_val}"
            );
            assert!(
                log_mass_par(&chains, 2, bad_lp, &mut rng(72)).is_none(),
                "parallel log_mass_par accepted bad reference eval {bad_val}"
            );
        }

        // Above `PAR_WORK_THRESHOLD` (16_384): `d = 32`, `n = 300` -> `n_ref = 600`, `n_ref * d = 19_200`.
        let d_big = 32;
        let l_big = identity(d_big, 1.0);
        let mean_big = vec![0.0; d_big];
        let draws_big = gaussian(&mut rng(81), 300, &mean_big, &l_big);
        let levels_big: Vec<f64> = draws_big
            .iter()
            .map(|x| gaussian_log_kernel(x, &mean_big, &l_big))
            .collect();
        let chains_big = [Chain {
            draws: &draws_big,
            levels: &levels_big,
            cuts: 0,
        }];
        for bad_val in [f64::NAN, f64::INFINITY] {
            let bad_lp = |x: &[f64]| {
                if x[0] > 0.0 {
                    bad_val
                } else {
                    gaussian_log_kernel(x, &mean_big, &l_big)
                }
            };
            assert!(
                log_mass_par(&chains_big, 2, bad_lp, &mut rng(82)).is_none(),
                "above-threshold log_mass_par accepted bad reference eval {bad_val}"
            );
        }

        // Genuine `-inf` (outside support) remains valid zero target density.
        let half_space_lp = |x: &[f64]| {
            if x[0] > 2.5 {
                f64::NEG_INFINITY
            } else {
                gaussian_log_kernel(x, &mean, &l)
            }
        };
        assert!(log_mass(&chains, 2, half_space_lp, &mut rng(73)).is_some());
        assert!(log_mass_par(&chains, 2, half_space_lp, &mut rng(73)).is_some());
    }

    #[test]
    fn log_mass_and_log_mass_par_are_bit_identical_above_rayon_threshold() {
        // `d = 64`, `n = 520` -> `half = 260`, `half * d = 16_640 > PAR_WORK_THRESHOLD (16_384)`
        // and `n_ref * d = 66_560 > PAR_WORK_THRESHOLD`, exercising BOTH `own_log_ratios` and
        // `bridge_par` Rayon paths.
        let d = 64;
        let l = ridge(d, 25.0);
        let mean = vec![0.25; d];
        let draws = gaussian(&mut rng(404), 520, &mean, &l);
        let levels: Vec<f64> = draws
            .iter()
            .map(|x| gaussian_log_kernel(x, &mean, &l))
            .collect();
        let chains = [Chain {
            draws: &draws,
            levels: &levels,
            cuts: 0,
        }];
        let lp = |x: &[f64]| gaussian_log_kernel(x, &mean, &l);
        let serial = log_mass(&chains, 2, lp, &mut rng(56)).expect("serial");
        let parallel = log_mass_par(&chains, 2, lp, &mut rng(56)).expect("parallel");
        assert_eq!(serial.value.to_bits(), parallel.value.to_bits());
        assert_eq!(serial.lower.to_bits(), parallel.lower.to_bits());
        assert_eq!(serial.upper.to_bits(), parallel.upper.to_bits());
    }

    #[test]
    fn log_mass_and_log_mass_par_are_bit_identical() {
        let d = 12;
        let l = ridge(d, 50.0);
        let mean = vec![0.5; d];
        let draws = gaussian(&mut rng(303), 120, &mean, &l);
        let levels: Vec<f64> = draws
            .iter()
            .map(|x| gaussian_log_kernel(x, &mean, &l))
            .collect();
        let chains = [Chain {
            draws: &draws,
            levels: &levels,
            cuts: 0,
        }];
        let lp = |x: &[f64]| gaussian_log_kernel(x, &mean, &l);
        let serial = log_mass(&chains, 2, lp, &mut rng(55)).expect("serial");
        let parallel = log_mass_par(&chains, 2, lp, &mut rng(55)).expect("parallel");
        assert_eq!(serial.value.to_bits(), parallel.value.to_bits());
        assert_eq!(serial.lower.to_bits(), parallel.lower.to_bits());
        assert_eq!(serial.upper.to_bits(), parallel.upper.to_bits());
    }

    #[test]
    #[ignore = "manual release benchmark for Win #18"]
    fn bench_win18_basin_evidence() {
        use std::time::Instant;
        // 1. D=40 and D=80 `log_mass` and `log_mass_par` throughput
        for &d in &[40_usize, 80] {
            let l = ridge(d, 100.0);
            let mean = vec![1.0; d];
            let n = draws_to_weigh(d, 1);
            let draws = gaussian(&mut rng(100), n, &mean, &l);
            let levels: Vec<f64> = draws
                .iter()
                .map(|x| gaussian_log_kernel(x, &mean, &l))
                .collect();
            let chains = [Chain {
                draws: &draws,
                levels: &levels,
                cuts: 0,
            }];
            let lp = |x: &[f64]| gaussian_log_kernel(x, &mean, &l);
            let t0 = Instant::now();
            let m = log_mass(&chains, 2, lp, &mut rng(42)).expect("weigh");
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            let mp = log_mass_par(&chains, 2, lp, &mut rng(42)).expect("weigh par");
            let ms_par = t1.elapsed().as_secs_f64() * 1e3;
            let truth = gaussian_log_mass(&l, d);
            assert_eq!(m.value.to_bits(), mp.value.to_bits());
            println!(
                "BENCH BasinEvidence log_mass     D={d:2} (n={n:4}, 4n={:5}): wall={ms:8.2} ms  val={:.2}  lo={:.2}  hi={:.2}  truth={:.2}",
                4 * n,
                m.value,
                m.lower,
                m.upper,
                truth
            );
            println!(
                "BENCH BasinEvidence log_mass_par D={d:2} (n={n:4}, 4n={:5}): wall={ms_par:8.2} ms  val={:.2}  lo={:.2}  hi={:.2}  truth={:.2}",
                4 * n,
                mp.value,
                mp.lower,
                mp.upper,
                truth
            );
        }
        // 2. Deep -1e8-nat dead trap check
        let u = last_before(0.0, 1.0, |z| z < 4.59e8);
        let l_deep = last_before(0.0, -1.0, |z| z > -4.59e8);
        println!(
            "BENCH BasinEvidence deep_trap last_before: upper_at_4.59e8={u:e}  lower_at_-4.59e8={l_deep:e}"
        );
    }

    #[test]
    fn two_sample_level_is_symmetric_rejects_shifted_and_handles_low_ess_excursion() {
        let mut r = rng(19);
        let mut level =
            |mean: f64| -> Vec<f64> { (0..55).map(|_| mean + r.normal_f64()).collect() };

        // Same law: rarely splits, and symmetric in argument order.
        let mut same = 0usize;
        for _ in 0..200 {
            let a = level(0.0);
            let b = level(0.0);
            let ab = same_level_two_sample(&a, &b);
            assert_eq!(ab, same_level_two_sample(&b, &a));
            same += usize::from(ab);
        }
        assert!(same >= 190, "{same} of 200");

        // Shifted high-ESS chains (e.g. a converged straggler on a shoulder) are rejected.
        let apart = (0..200)
            .filter(|_| same_level_two_sample(&level(0.0), &level(2.5)))
            .count();
        assert!(apart <= 10, "{apart} of 200");
        assert!(!same_level_two_sample(&level(0.0), &level(9.0)));
        assert!(!same_level_two_sample(&[], &level(0.0)));

        // Completely disjoint levels (e.g. a low-ESS chain stuck on a 40-nat trap/shoulder)
        // must always be rejected even when `n_eff` is small.
        let body: Vec<f64> = (0..55).map(|_| 20.0 + r.normal_f64()).collect();
        let disjoint_trap: Vec<f64> = (0..24).map(|k| -20.0 + 0.05 * k as f64).collect();
        assert!(
            !same_level_two_sample(&body, &disjoint_trap),
            "completely disjoint low-ESS trap must not merge into main basin"
        );
        assert!(!same_level_two_sample(&disjoint_trap, &body));

        // Overlapping low-ESS correlated neck excursion (ess ~ 1-2) vs higher-ESS body chain:
        // harmonic n_eff <= min(ess_a, ess_b) avoids falsely splitting a connected funnel basin.
        let neck: Vec<f64> = (0..24).map(|k| 19.5 + 0.8 * k as f64).collect();
        assert!(
            same_level_two_sample(&body, &neck),
            "overlapping low-ESS funnel neck excursion must not be falsely split from body"
        );
        assert!(same_level_two_sample(&neck, &body));
    }
}
