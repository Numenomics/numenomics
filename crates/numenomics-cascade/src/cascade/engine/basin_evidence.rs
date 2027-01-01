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
//! - It is cross-fitted across disjoint independent chain folds: when two or more chains share
//!   a basin, fixed even/odd chain folds fit each other's reference
//!   (`splitChainCrossFit_from_prod_evalue`). Without an independent pilot or a second
//!   independent chain, single-chain calls return `upper = f64::INFINITY` and never certify
//!   [`negligible`].
//!
//! # Error bound
//!
//! With `r = exp(lp) / q`, draws from `q` average `r` to the mass of the whole posterior, and
//! the bridge identity `Z E_p[h / (h + r)] = h E_q[r / (h + r)]` ties the mass `Z` of a basin to
//! the draws `p` inside it. From either one follows, for every candidate mass, a product over the
//! draws whose expectation is at most one if the candidate is right (`log_e_total`,
//! `log_e_basin`). By Markov's inequality it exceeds `1 / p` with probability at most `p`, so
//! the candidates for which it does not are a confidence interval, at every sample size and for
//! every shape of the basin. No variance has to be estimated, which is what misleads a standard
//! error when the overlap is small: the interval then becomes wide instead.
//!
//! The lower bound is one on the whole posterior and needs nothing from the chains. The upper
//! bound on a basin does. Every chain is judged on its own and the widest bound counts, so the
//! chains need not have mixed: each may sample a part of the basin with an unknown share of its
//! mass. The mean over the draws of all chains would assume those shares, and can be off by any
//! amount if the chains disagree.
//!
//! # Formal grounding (`Numenomics/pudding#181`) and exact boundary
//!
//! `BasinEvidence.lean` and `DependentBasinEvidence.lean` (`Numenomics/pudding#181`) prove the
//! bridge identity, the dependent-chain upper e-value, and the wrong-drop measure bound without
//! assuming i.i.d. draws within a chain:
//!
//! - **Strict `effective = 1` (`DependentBasinEvidence.upperBet_one_valid`,
//!   `upperTest_one_reject`, `dependent_wrong_drop_measure_le`):** dependent MCMC chains are
//!   certified strictly at exponent `1` in both the bridge scale `ln h = z + ln(n_q)` and the
//!   per-chain log-mean `1 / n_p`, with zero evaluation-half ESS snooping. Feeding an exponent
//!   `> 1` into `upperBet` violates `EValue` on duplicated/dependent chains
//!   (`upperBet_two_duplicated_fails`).
//! - **Unmixed multi-chain protection (`unmix_one_valid`, `indepChains_unmixed_fails`):**
//!   keeping the per-chain minimum (`min_k`) at `effective = 1` remains a valid `EValue` even
//!   when chains sit in unequal-weight sub-basins, whereas multiplying across unmixed chains
//!   (`upperBetIndepChains`) violates `EValue` (`159068 / 136161 > 1`).
//! - **Generative-branded disjoint reference freezing (`pilotFrozen_from_prod_evalue`,
//!   `splitChainCrossFit_from_prod_evalue`, `frozen_reference_valid` vs
//!   `crossfit_reference_bias_counterexample`):** fitting the reference density on the same draws
//!   it evaluates violates `EValue` even at exponent `1` (`4200 / 3971 > 1`). Here Rust
//!   typestate with invariant generative lifetime branding (`for<'brand>` via
//!   [`with_pilot_eval_split`] / [`with_cross_fit_split`] + [`PilotFrozenReference`] +
//!   [`DrawFold`] + irreflexive `DisjointFrom`) prevents both same-fold evaluation AND cross-split
//!   `split(X, Y)` / `split(Y, X)` pairing at compile time, while runtime pairwise slice
//!   anti-aliasing rejects identical or partially overlapping backing slices across all chains.
//! - **Exact formal boundary (what callers must supply, not proved by `pudding#181` alone):**
//!   - Single-chain [`log_mass`] (no independent pilot) returns `upper = f64::INFINITY`: serial
//!     dependence across a chronological split breaks the product-measure hypothesis of
//!     `splitChainCrossFit_from_prod_evalue`, so uncertified single-chain calls can never drop a
//!     basin. Single-chain dropping requires an independent pilot via [`log_mass_pilot_frozen`]
//!     or [`log_mass_frozen_t_pilot`] (`pilotFrozen_from_prod_evalue`).
//!   - Multi-chain [`log_mass`] (`chains.len() >= 2`) requires the caller's chains to be mutually
//!     independent across parity folds, with basin membership fixed prior to evaluation draws (not
//!     snooped on the evaluation draws scored by `log_e_basin`) and weighted bridge coverage on
//!     the evaluated folds (`MarginalSample.bridge`).
//!   - The bounds are those of one decision with given groups of chains, not of all rounds taken
//!     together, and a part of the basin that no chain entered is beyond any such statement.
//!
//! `negligible` drops a basin only if the bounds prove it negligible, by a rule verified
//! with `cargo anneal` (`numenomics_kernels::basin_evidence`). A basin that cannot be weighed
//! is never dropped.

use core::marker::PhantomData;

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
pub(crate) const CONNECTED_DROP_NATS: f64 = super::scout::MERGE_BARRIER_NATS;

/// Base constant for the dimension-aware single-pilot bridge forward median-gap sanity guard
/// (`MAX_PILOT_BRIDGE_MEDIAN_GAP_BASE_NATS + MAX_PILOT_BRIDGE_MEDIAN_GAP_PER_DIM_NATS * d`).
const MAX_PILOT_BRIDGE_MEDIAN_GAP_BASE_NATS: f64 = 15.0;

/// Per-dimension allowance added to [`MAX_PILOT_BRIDGE_MEDIAN_GAP_BASE_NATS`] so legitimate
/// moderate scale mismatches in high dimension (e.g., 64D `N(0, I)` vs centered `t_8(0, 1.5 I)`)
/// are not falsely rejected while cross-basin explosions remain caught.
const MAX_PILOT_BRIDGE_MEDIAN_GAP_PER_DIM_NATS: f64 = 0.5;

/// Maximum one-sided upper uncertainty `upper - value` in nats for a single-pilot bridge before
/// rejecting it as uncalibrated.
const MAX_PILOT_BRIDGE_UPPER_GAP_NATS: f64 = 25.0;

/// Maximum total confidence-interval width `upper - lower` in nats for a basin to be treated as
/// well-calibrated during chain allocation (permits healthy `effective = 1.0` high-dimensional or
/// curved multi-explorer basins while catching wide uncalibrated intervals and `upper = +inf`).
const MAX_CALIBRATED_INTERVAL_NATS: f64 = 35.0;

/// Chance of telling two chains of one basin apart. Affects only the effort: see
/// [`group_chains`].
const FALSE_SPLIT_PROBABILITY: f64 = 0.05;

/// Draws that a chain keeps at least when its burn-in is dropped, see [`settled_from`].
const MIN_SETTLED: usize = 16;

/// Share of the allowed error that a chain gives up with every half that it drops.
const CUT: f64 = 0.1;

/// Degrees of freedom above which the reference keeps no heavier tails.
pub(crate) const MAX_REFERENCE_DOF: f64 = 8.0;

/// Certified dependent-chain exponent (`DependentBasinEvidence.upperBet_one_valid`,
/// `Numenomics/pudding#181`). Never estimated from evaluation draws and never raised above `1.0`.
const CERTIFIED_EFFECTIVE_DRAWS: f64 = 1.0;

/// Fixed tilt grid `b_j > 0` (`a_j = exp(-b_j) in (0, 1)`) for `log_e_basin` at
/// `effective = 1.0` (`DependentBasinEvidence.upperTest_one_reject`).
///
/// At `effective = 1`, each tilt's log-evidence is bounded above by `b_j`, while the rejection
/// level for `WRONG_DROP_PROBABILITY = 1e-3` is at least `ln(2 / 1e-3) - ln(0.9) ≈ 7.71` nats
/// (`+ 2.30 * cuts`). Starting at `10.5` omits dead tilts `b <= 7.7` that can never cross the
/// rejection threshold while spanning up to `64.0` so chains with many burn-in cuts still resolve
/// finite upper bounds.
const UPPER_TILTS: [f64; 6] = [10.5, 13.0, 16.0, 20.0, 30.0, 64.0];

/// Invariant generative lifetime brand tying [`DrawFold`], [`PilotFrozenReference`], and
/// [`CertifiedBridgeRatios`] to one specific validated disjoint split.
type InvariantBrand<'brand> = PhantomData<fn(&'brand ()) -> &'brand ()>;

mod sealed {
    pub trait SplitTag: Send + Sync {}
    /// Strictly irreflexive disjointness relation between a reference-fitting fold (`Other`) and
    /// an evaluation fold (`Self`). No tag implements `DisjointFrom<Self>`, so evaluating a
    /// [`super::PilotFrozenReference`] on the same fold that fitted it is a compile-time error.
    pub trait DisjointFrom<Other: SplitTag>: SplitTag {}
}

/// Fold A of a disjoint two-fold cross-chain split (even-indexed chains under
/// `DependentBasinEvidence.splitChainCrossFit_from_prod_evalue`).
#[derive(Clone, Copy, Debug)]
pub struct FoldA;
impl sealed::SplitTag for FoldA {}

/// Fold B of a disjoint two-fold cross-chain split (odd-indexed chains under
/// `DependentBasinEvidence.splitChainCrossFit_from_prod_evalue`).
#[derive(Clone, Copy, Debug)]
pub struct FoldB;
impl sealed::SplitTag for FoldB {}

/// Explicit held-out pilot fold (`DependentBasinEvidence.pilotFrozen_from_prod_evalue`).
#[derive(Clone, Copy, Debug)]
pub struct Pilot;
impl sealed::SplitTag for Pilot {}

/// External prior-phase frozen parametric reference tag (e.g., Phase-0 scout Student-`t`
/// reference frozen before any evaluation chain ran; `pilotFrozen_from_prod_evalue`).
#[derive(Clone, Copy, Debug)]
pub struct ExternalPilot;
impl sealed::SplitTag for ExternalPilot {}

/// Explicit evaluation fold disjoint from [`Pilot`] or [`ExternalPilot`]
/// (`DependentBasinEvidence.pilotFrozen_from_prod_evalue`).
#[derive(Clone, Copy, Debug)]
pub struct Eval;
impl sealed::SplitTag for Eval {}

impl sealed::DisjointFrom<FoldB> for FoldA {}
impl sealed::DisjointFrom<FoldA> for FoldB {}
impl sealed::DisjointFrom<Pilot> for Eval {}
impl sealed::DisjointFrom<ExternalPilot> for Eval {}

/// Draws of one chain in time order, with the log-density of each.
#[derive(Clone, Copy, Debug)]
pub struct Chain<'a> {
    /// Parameter draws in time order (every draw must have identical dimension `d > 0`).
    pub draws: &'a [Vec<f64>],
    /// Target log-density evaluated at each draw in `draws` (`levels.len() == draws.len()`).
    pub levels: &'a [f64],
    /// How often its older half was dropped as burn-in (`settled_from`).
    pub cuts: u32,
}

/// What the draws in a basin tell about its log mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogMass {
    /// Point estimate (Meng–Wong bridge).
    pub value: f64,
    /// Lower bound on the log mass of the whole posterior. It rests on fresh draws from the
    /// normalized reference alone, which may reach into other basins, and on no assumption about
    /// the chains.
    pub lower: f64,
    /// Certified upper bound on the log mass of the basin (`f64::INFINITY` when uncertified, e.g.
    /// single-chain calls without an independent pilot).
    pub upper: f64,
}

/// Whether `mass` has finite bounds and bounded total interval width
/// (`upper - lower <= MAX_CALIBRATED_INTERVAL_NATS`).
pub(crate) fn is_calibrated_mass(mass: LogMass) -> bool {
    mass.value.is_finite()
        && mass.lower.is_finite()
        && mass.upper.is_finite()
        && (mass.upper - mass.lower) <= MAX_CALIBRATED_INTERVAL_NATS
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
/// - When `chains.len() >= 2`, uses cross-chain split cross-fitting (fixed even/odd chain folds,
///   matching `DependentBasinEvidence.splitChainCrossFit_from_prod_evalue`) with full pairwise
///   slice anti-aliasing and ragged-dimension validation.
/// - When `chains.len() == 1` (no independent pilot), serial dependence across chronological halves
///   violates `splitChainCrossFit_from_prod_evalue`, so `value` and the unconditionally valid
///   reference-only `lower` bound are computed while `upper` is pinned to `f64::INFINITY` (never
///   certifying `negligible()`). For certified single-chain upper bounds, use
///   [`log_mass_pilot_frozen`] or [`log_mass_frozen_t_pilot`] with an independent pilot.
///
/// `None` if the draws are ragged, aliased/overlapping, or do not determine a full-rank reference.
pub(crate) fn log_mass(
    chains: &[Chain<'_>],
    n_basins: usize,
    mut log_density: impl FnMut(&[f64]) -> f64,
    rng: &mut Substream,
) -> Option<LogMass> {
    if chains.len() == 1 {
        return single_chain_uncertified_log_mass(&chains[0], n_basins, &mut log_density, rng);
    }
    let cuts = chains.iter().map(|c| c.cuts).max().unwrap_or(0);
    with_cross_fit_split(chains, |fold_a, fold_b| {
        let a = PilotFrozenReference::fit(&fold_a)?
            .evaluate_bridge(&fold_b, &mut log_density, rng)?
            .finish_bridge(n_basins, cuts)?;
        let b = PilotFrozenReference::fit(&fold_b)?
            .evaluate_bridge(&fold_a, &mut log_density, rng)?
            .finish_bridge(n_basins, cuts)?;
        Some(LogMass {
            value: 0.5 * (a.value + b.value),
            lower: a.lower.max(b.lower),
            upper: a.upper.max(b.upper),
        })
    })?
}

/// Parallel variant of [`log_mass`] for `Sync` target closures: evaluates both reference draws
/// and `log_density` inside `crate::par::par_map` with per-draw counter-based substreams,
/// producing bit-identical results to [`log_mass`].
#[allow(dead_code)]
pub(crate) fn log_mass_par(
    chains: &[Chain<'_>],
    n_basins: usize,
    log_density: impl Fn(&[f64]) -> f64 + Sync,
    rng: &mut Substream,
) -> Option<LogMass> {
    if chains.len() == 1 {
        return single_chain_uncertified_log_mass_par(&chains[0], n_basins, &log_density, rng);
    }
    let cuts = chains.iter().map(|c| c.cuts).max().unwrap_or(0);
    with_cross_fit_split(chains, |fold_a, fold_b| {
        let a = PilotFrozenReference::fit(&fold_a)?
            .evaluate_bridge_par(&fold_b, &log_density, rng)?
            .finish_bridge(n_basins, cuts)?;
        let b = PilotFrozenReference::fit(&fold_b)?
            .evaluate_bridge_par(&fold_a, &log_density, rng)?
            .finish_bridge(n_basins, cuts)?;
        Some(LogMass {
            value: 0.5 * (a.value + b.value),
            lower: a.lower.max(b.lower),
            upper: a.upper.max(b.upper),
        })
    })?
}

/// Single-chain fallback when no independent pilot is available: estimates `value` and computes
/// the unconditionally valid reference-only `lower` bound (`log_e_total`), while returning an
/// uninformative `upper = f64::INFINITY` so uncertified single-chain calls can never trigger
/// `negligible()`.
fn single_chain_uncertified_log_mass(
    chain: &Chain<'_>,
    n_basins: usize,
    log_density: &mut impl FnMut(&[f64]) -> f64,
    rng: &mut Substream,
) -> Option<LogMass> {
    let d = validate_chains_and_dim(std::slice::from_ref(chain))?;
    let half = chain.draws.len() / 2;
    if half < d + 2 {
        return None;
    }
    let first = Chain {
        draws: &chain.draws[..half],
        levels: &chain.levels[..half],
        cuts: chain.cuts,
    };
    let second = Chain {
        draws: &chain.draws[half..],
        levels: &chain.levels[half..],
        cuts: chain.cuts,
    };
    let (va, la) = with_pilot_eval_split(&[first], &[second], |fit_fold, eval_fold| {
        PilotFrozenReference::fit(&fit_fold)?
            .evaluate_bridge(&eval_fold, log_density, rng)?
            .finish_value_and_lower(n_basins)
    })??;
    let (vb, lb) = with_pilot_eval_split(&[second], &[first], |fit_fold, eval_fold| {
        PilotFrozenReference::fit(&fit_fold)?
            .evaluate_bridge(&eval_fold, log_density, rng)?
            .finish_value_and_lower(n_basins)
    })??;
    Some(LogMass {
        value: 0.5 * (va + vb),
        lower: la.max(lb),
        upper: f64::INFINITY,
    })
}

/// Parallel variant of [`single_chain_uncertified_log_mass`], bit-identical to serial execution.
#[allow(dead_code)]
fn single_chain_uncertified_log_mass_par(
    chain: &Chain<'_>,
    n_basins: usize,
    log_density: &(impl Fn(&[f64]) -> f64 + Sync),
    rng: &mut Substream,
) -> Option<LogMass> {
    let d = validate_chains_and_dim(std::slice::from_ref(chain))?;
    let half = chain.draws.len() / 2;
    if half < d + 2 {
        return None;
    }
    let first = Chain {
        draws: &chain.draws[..half],
        levels: &chain.levels[..half],
        cuts: chain.cuts,
    };
    let second = Chain {
        draws: &chain.draws[half..],
        levels: &chain.levels[half..],
        cuts: chain.cuts,
    };
    let (va, la) = with_pilot_eval_split(&[first], &[second], |fit_fold, eval_fold| {
        PilotFrozenReference::fit(&fit_fold)?
            .evaluate_bridge_par(&eval_fold, log_density, rng)?
            .finish_value_and_lower(n_basins)
    })??;
    let (vb, lb) = with_pilot_eval_split(&[second], &[first], |fit_fold, eval_fold| {
        PilotFrozenReference::fit(&fit_fold)?
            .evaluate_bridge_par(&eval_fold, log_density, rng)?
            .finish_value_and_lower(n_basins)
    })??;
    Some(LogMass {
        value: 0.5 * (va + vb),
        lower: la.max(lb),
        upper: f64::INFINITY,
    })
}

/// Weigh `eval` chains against a reference permanently frozen on a memory-disjoint independent
/// `pilot` draw set (`DependentBasinEvidence.pilotFrozen_from_prod_evalue`,
/// `Numenomics/pudding#181`). Valid even for a single evaluation chain (`eval.len() == 1`) at
/// `effective = 1.0`.
///
/// Returns `None` if `pilot` and `eval` overlap in memory, contain ragged/mismatched dimensions,
/// or cannot determine a full-rank reference density.
pub fn log_mass_pilot_frozen(
    pilot: &[Chain<'_>],
    eval: &[Chain<'_>],
    n_basins: usize,
    mut log_density: impl FnMut(&[f64]) -> f64,
    rng: &mut Substream,
) -> Option<LogMass> {
    let cuts = eval.iter().map(|c| c.cuts).max().unwrap_or(0);
    with_pilot_eval_split(pilot, eval, |pilot_fold, eval_fold| {
        PilotFrozenReference::fit(&pilot_fold)?
            .evaluate_bridge(&eval_fold, &mut log_density, rng)?
            .finish_pilot_bridge_with_union_bound(n_basins, cuts, 1)
    })?
}

/// Weigh `eval` chains against a pre-frozen multivariate-`t` reference `t_dof(mean, L Lᵀ)` from
/// an independent prior phase (such as Phase-0 `scout`), touching zero draws from `eval` to fit
/// the reference (`DependentBasinEvidence.pilotFrozen_from_prod_evalue`, `upperBet_one_valid`).
///
/// `n_pilot_choices` (`>= 1`) specifies the size of the finite pre-frozen reference pool from
/// which `(mean, chol, dof)` was chosen, applying an exact Bonferroni union bound
/// (`level += ln(n_pilot_choices)`) so even data-dependent selection among `n_pilot_choices`
/// fixed Phase-0 references preserves unconditional `WRONG_DROP_PROBABILITY`.
///
/// Returns `None` if `n_pilot_choices == 0`, `(mean, chol, dof)` is invalid/non-finite/non-PD,
/// or if `eval` is empty, ragged, or contains overlapping chain slices.
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub fn log_mass_frozen_t_pilot(
    mean: &[f64],
    chol: &[f64],
    dof: f64,
    eval: &[Chain<'_>],
    n_basins: usize,
    n_pilot_choices: usize,
    mut log_density: impl FnMut(&[f64]) -> f64,
    rng: &mut Substream,
) -> Option<LogMass> {
    if n_pilot_choices == 0 {
        return None;
    }
    let d = validate_chains_and_dim(eval)?;
    if mean.len() != d || chol.len() != d * d || !(dof.is_finite() && dof > 0.0) {
        return None;
    }
    if !mean.iter().all(|v| v.is_finite()) || !chol.iter().all(|v| v.is_finite()) {
        return None;
    }
    for i in 0..d {
        if !(chol[i * d + i] > 0.0) {
            return None;
        }
    }
    let d_f = d as f64;
    let log_norm = lgamma(0.5 * (dof + d_f))
        - lgamma(0.5 * dof)
        - 0.5 * d_f * (dof * std::f64::consts::PI).ln()
        - 0.5 * linalg::chol_log_det(chol, d);
    if !log_norm.is_finite() {
        return None;
    }
    let cuts = eval.iter().map(|c| c.cuts).max().unwrap_or(0);
    let eval_fold = DrawFold::<Eval>::from_validated_chains(eval, d);
    let reference = PilotFrozenReference::<ExternalPilot> {
        mean: mean.to_vec(),
        chol: chol.to_vec(),
        dof,
        log_norm,
        _brand: PhantomData,
        _fit_tag: PhantomData,
    };
    reference
        .evaluate_bridge(&eval_fold, &mut log_density, rng)?
        .finish_pilot_bridge_with_union_bound(n_basins, cuts, n_pilot_choices)
}

/// Draws and log-densities belonging to one disjoint fold `Tag` inside a specific generative
/// brand `'brand`.
///
/// Private fields and invariant `'brand` ensure a `DrawFold` can only be produced by
/// [`with_pilot_eval_split`] or [`with_cross_fit_split`] and cannot be mixed across separate
/// split invocations.
#[derive(Debug)]
pub struct DrawFold<'brand, 'a, Tag: sealed::SplitTag> {
    draws: Vec<&'a [Vec<f64>]>,
    log_density: Vec<&'a [f64]>,
    dim: usize,
    _brand: InvariantBrand<'brand>,
    _tag: PhantomData<Tag>,
}

impl<'a, Tag: sealed::SplitTag> DrawFold<'_, 'a, Tag> {
    fn new(dim: usize) -> Self {
        Self {
            draws: Vec::new(),
            log_density: Vec::new(),
            dim,
            _brand: PhantomData,
            _tag: PhantomData,
        }
    }

    fn push(&mut self, draws: &'a [Vec<f64>], log_density: &'a [f64]) {
        self.draws.push(draws);
        self.log_density.push(log_density);
    }

    fn from_validated_chains(chains: &[Chain<'a>], dim: usize) -> Self {
        let mut fold = Self::new(dim);
        for chain in chains {
            if !chain.draws.is_empty() {
                fold.push(chain.draws, chain.levels);
            }
        }
        fold
    }

    /// Total number of draws across all chains in this fold.
    pub fn len(&self) -> usize {
        self.draws.iter().map(|c| c.len()).sum()
    }

    /// Whether this fold holds zero draws.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Pairwise memory-range overlap check for two slices.
fn slices_overlap<T>(a: &[T], b: &[T]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let a_lo = a.as_ptr() as usize;
    let a_hi = a_lo.saturating_add(std::mem::size_of_val(a));
    let b_lo = b.as_ptr() as usize;
    let b_hi = b_lo.saturating_add(std::mem::size_of_val(b));
    a_lo < b_hi && b_lo < a_hi
}

/// Validate that `chains` is non-empty, every chain has matching `draws`/`levels` lengths, every
/// draw across every chain has identical dimension `d > 0` (rejecting ragged draws), and no two
/// chains share or partially overlap in backing `draws` or `levels` slice memory.
fn validate_chains_and_dim(chains: &[Chain<'_>]) -> Option<usize> {
    let mut dim: Option<usize> = None;
    let mut non_empty: Vec<&Chain<'_>> = Vec::with_capacity(chains.len());
    for chain in chains {
        if chain.draws.len() != chain.levels.len() {
            return None;
        }
        if chain.draws.is_empty() {
            continue;
        }
        for draw in chain.draws {
            let d = draw.len();
            if d == 0 {
                return None;
            }
            match dim {
                None => dim = Some(d),
                Some(expected) if expected != d => return None,
                Some(_) => {}
            }
        }
        non_empty.push(chain);
    }
    let d = dim?;
    for i in 0..non_empty.len() {
        for j in (i + 1)..non_empty.len() {
            if slices_overlap(non_empty[i].draws, non_empty[j].draws)
                || slices_overlap(non_empty[i].levels, non_empty[j].levels)
            {
                return None;
            }
        }
    }
    Some(d)
}

/// Run `f` inside a fresh generative lifetime brand `'brand` pairing a held-out [`Pilot`] fold
/// with a memory-disjoint [`Eval`] fold (`DependentBasinEvidence.pilotFrozen_from_prod_evalue`).
///
/// Returns `None` if either set is empty, any draw is ragged (`x.len() != d`), any chain has
/// mismatched `draws`/`levels`, or any two slices across `pilot` and `eval` overlap in memory.
///
/// ### Compile-time anti-bypass guarantees
///
/// Valid pilot-frozen usage compiles and runs:
///
/// ```
/// use numenomics_cascade::cascade::engine::basin_evidence::{
///     Chain, PilotFrozenReference, with_pilot_eval_split,
/// };
/// use numenomics_core::rng::{PhaseDomain, Substream};
///
/// let pilot_draws = vec![vec![-1.0], vec![0.0], vec![1.0], vec![0.5]];
/// let pilot_levels: Vec<f64> = pilot_draws.iter().map(|x| -0.5 * x[0] * x[0]).collect();
/// let eval_draws = vec![vec![-0.5], vec![0.2], vec![0.8], vec![-0.3]];
/// let eval_levels: Vec<f64> = eval_draws.iter().map(|x| -0.5 * x[0] * x[0]).collect();
/// let pilot = [Chain { draws: &pilot_draws, levels: &pilot_levels, cuts: 0 }];
/// let eval = [Chain { draws: &eval_draws, levels: &eval_levels, cuts: 0 }];
/// let mut rng = Substream::new(1, PhaseDomain::Pilot, 0, 0);
/// let mass = with_pilot_eval_split(&pilot, &eval, |p, e| {
///     let frozen = PilotFrozenReference::fit(&p)?;
///     frozen
///         .evaluate_bridge(&e, &mut |x| -0.5 * x[0] * x[0], &mut rng)?
///         .finish_bridge(2, 0)
/// })
/// .flatten();
/// assert!(mass.is_some());
/// ```
///
/// Evaluating a reference against the same fold that fitted it is a compile-time error:
///
/// ```compile_fail
/// use numenomics_cascade::cascade::engine::basin_evidence::{
///     Chain, PilotFrozenReference, with_pilot_eval_split,
/// };
/// use numenomics_core::rng::{PhaseDomain, Substream};
///
/// let pilot_draws = vec![vec![-1.0], vec![0.0], vec![1.0], vec![0.5]];
/// let pilot_levels = vec![-0.5, 0.0, -0.5, -0.125];
/// let eval_draws = vec![vec![-0.5], vec![0.2], vec![0.8], vec![-0.3]];
/// let eval_levels = vec![-0.125, -0.02, -0.32, -0.045];
/// let pilot = [Chain { draws: &pilot_draws, levels: &pilot_levels, cuts: 0 }];
/// let eval = [Chain { draws: &eval_draws, levels: &eval_levels, cuts: 0 }];
/// let mut rng = Substream::new(1, PhaseDomain::Pilot, 0, 0);
/// let _ = with_pilot_eval_split(&pilot, &eval, |p, _e| {
///     let frozen = PilotFrozenReference::fit(&p).unwrap();
///     // Compile error: `Pilot` does not implement `DisjointFrom<Pilot>`.
///     let _ = frozen.evaluate_bridge(&p, &mut |x| -0.5 * x[0] * x[0], &mut rng);
/// });
/// ```
///
/// Cross-pairing two splits `split(X, Y)` + `split(Y, X)` to evaluate `ref(X)` against `eval(X)`
/// is a compile-time error because each call has a distinct invariant `'brand`:
///
/// ```compile_fail
/// use numenomics_cascade::cascade::engine::basin_evidence::{
///     Chain, PilotFrozenReference, with_pilot_eval_split,
/// };
/// use numenomics_core::rng::{PhaseDomain, Substream};
///
/// let x_draws = vec![vec![-1.0], vec![0.0], vec![1.0], vec![0.5]];
/// let x_levels = vec![-0.5, 0.0, -0.5, -0.125];
/// let y_draws = vec![vec![-0.5], vec![0.2], vec![0.8], vec![-0.3]];
/// let y_levels = vec![-0.125, -0.02, -0.32, -0.045];
/// let x = [Chain { draws: &x_draws, levels: &x_levels, cuts: 0 }];
/// let y = [Chain { draws: &y_draws, levels: &y_levels, cuts: 0 }];
/// let mut rng = Substream::new(1, PhaseDomain::Pilot, 0, 0);
/// let _ = with_pilot_eval_split(&x, &y, |pilot_x, _eval_y| {
///     let ref_on_x = PilotFrozenReference::fit(&pilot_x).unwrap();
///     let _ = with_pilot_eval_split(&y, &x, |_pilot_y, eval_x| {
///         // Compile error: invariant `'brand` of `ref_on_x` cannot unify with `eval_x`.
///         let _ = ref_on_x.evaluate_bridge(&eval_x, &mut |v| -0.5 * v[0] * v[0], &mut rng);
///     });
/// });
/// ```
///
/// Escaping a branded [`PilotFrozenReference`] out of the split closure is also rejected:
///
/// ```compile_fail
/// use numenomics_cascade::cascade::engine::basin_evidence::{
///     Chain, PilotFrozenReference, with_pilot_eval_split,
/// };
///
/// let x_draws = vec![vec![-1.0], vec![0.0], vec![1.0], vec![0.5]];
/// let x_levels = vec![-0.5, 0.0, -0.5, -0.125];
/// let y_draws = vec![vec![-0.5], vec![0.2], vec![0.8], vec![-0.3]];
/// let y_levels = vec![-0.125, -0.02, -0.32, -0.045];
/// let x = [Chain { draws: &x_draws, levels: &x_levels, cuts: 0 }];
/// let y = [Chain { draws: &y_draws, levels: &y_levels, cuts: 0 }];
/// // Compile error: `'brand` cannot escape `with_pilot_eval_split`.
/// let _leaked = with_pilot_eval_split(&x, &y, |pilot_x, _eval_y| {
///     PilotFrozenReference::fit(&pilot_x).unwrap()
/// });
/// ```
pub fn with_pilot_eval_split<'a, R>(
    pilot: &[Chain<'a>],
    eval: &[Chain<'a>],
    f: impl for<'brand> FnOnce(DrawFold<'brand, 'a, Pilot>, DrawFold<'brand, 'a, Eval>) -> R,
) -> Option<R> {
    let mut all: Vec<Chain<'a>> = Vec::with_capacity(pilot.len() + eval.len());
    all.extend_from_slice(pilot);
    all.extend_from_slice(eval);
    let d = validate_chains_and_dim(&all)?;
    let pilot_fold = DrawFold::<Pilot>::from_validated_chains(pilot, d);
    let eval_fold = DrawFold::<Eval>::from_validated_chains(eval, d);
    if pilot_fold.is_empty() || eval_fold.is_empty() {
        return None;
    }
    Some(f(pilot_fold, eval_fold))
}

/// Partition `chains` (`chains.len() >= 2`) by fixed data-independent chain-index parity
/// (`i % 2 == 0` -> [`FoldA`], `i % 2 == 1` -> [`FoldB`]) inside a fresh generative lifetime
/// brand `'brand` (`DependentBasinEvidence.splitChainCrossFit_from_prod_evalue`).
///
/// Returns `None` if fewer than 2 non-empty chains exist, any draw is ragged, or any two chains
/// share or partially overlap in backing slice memory.
pub fn with_cross_fit_split<'a, R>(
    chains: &[Chain<'a>],
    f: impl for<'brand> FnOnce(DrawFold<'brand, 'a, FoldA>, DrawFold<'brand, 'a, FoldB>) -> R,
) -> Option<R> {
    if chains.len() < 2 {
        return None;
    }
    let d = validate_chains_and_dim(chains)?;
    let mut fold_a = DrawFold::<FoldA>::new(d);
    let mut fold_b = DrawFold::<FoldB>::new(d);
    for (i, chain) in chains.iter().enumerate() {
        if chain.draws.is_empty() {
            continue;
        }
        if i % 2 == 0 {
            fold_a.push(chain.draws, chain.levels);
        } else {
            fold_b.push(chain.draws, chain.levels);
        }
    }
    if fold_a.is_empty() || fold_b.is_empty() {
        return None;
    }
    Some(f(fold_a, fold_b))
}

/// Permanently frozen multivariate-`t` reference density `t_dof(mean, L Lᵀ)` fitted solely on
/// [`DrawFold<'brand, '_, FitTag>`].
///
/// Exposes zero `&mut self` methods and only evaluates bridge ratios against a statically disjoint
/// [`DrawFold<'brand, '_, EvalTag>`] (`EvalTag: DisjointFrom<FitTag>`) sharing the exact same
/// invariant `'brand`, preventing both in-sample evaluation and cross-split pairing
/// (`DependentBasinEvidence.crossfit_reference_bias_counterexample`).
#[derive(Debug)]
pub struct PilotFrozenReference<'brand, FitTag: sealed::SplitTag> {
    mean: Vec<f64>,
    chol: Vec<f64>,
    dof: f64,
    log_norm: f64,
    _brand: InvariantBrand<'brand>,
    _fit_tag: PhantomData<FitTag>,
}

impl<'brand, FitTag: sealed::SplitTag> PilotFrozenReference<'brand, FitTag> {
    /// Posterior predictive of a Gaussian under the invariant prior, given the draws of
    /// `fit_draws`: `t_{n-d}(mean, (n+1) / (n (n-d)) S)` with the scatter matrix `S`.
    #[allow(clippy::cast_precision_loss)]
    pub fn fit(fit_draws: &DrawFold<'brand, '_, FitTag>) -> Option<Self> {
        let d = fit_draws.dim;
        let n = fit_draws.len();
        if d == 0 || n < d + 2 {
            return None;
        }
        let n_f = n as f64;
        let draws = || fit_draws.draws.iter().copied().flatten();
        let mut mean = vec![0.0_f64; d];
        for x in draws() {
            if x.len() != d {
                return None;
            }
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
            _brand: PhantomData,
            _fit_tag: PhantomData,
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
        debug_assert_eq!(x.len(), d);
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

    /// Evaluate bridge log-ratios against a statically disjoint `eval_draws` fold from the same
    /// branded split and fresh reference draws from `self`.
    #[allow(clippy::cast_precision_loss)]
    pub fn evaluate_bridge<EvalTag>(
        &self,
        eval_draws: &DrawFold<'brand, '_, EvalTag>,
        log_density: &mut impl FnMut(&[f64]) -> f64,
        rng: &mut Substream,
    ) -> Option<CertifiedBridgeRatios<'brand, FitTag, EvalTag>>
    where
        EvalTag: sealed::DisjointFrom<FitTag>,
    {
        let d = self.mean.len();
        if eval_draws.dim != d {
            return None;
        }
        let own = own_log_ratios(self, eval_draws)?;
        if own.is_empty() {
            return None;
        }
        let n = eval_draws.len();
        let n_ref = REFERENCE_DRAWS * n;
        let draw_seed = rng.next_u64();
        let phase_key = Philox4x32::derive_phase_key(draw_seed, PhaseDomain::Pilot);
        // Zero-solve reference draws with reused scratch buffers (zero per-draw heap allocation).
        let mut z_buf = vec![0.0_f64; d];
        let mut y_buf = vec![0.0_f64; d];
        let mut of_reference = Vec::with_capacity(n_ref);
        for k in 0..n_ref {
            let mut sub = Substream::from_phase_key(phase_key, 0, k as u64);
            let log_q = self.draw_with_log_density_into(&mut sub, &mut z_buf, &mut y_buf);
            let lp = log_density(&y_buf);
            of_reference.push(checked_bridge_log_ratio(lp, log_q).ok()?);
        }
        Some(CertifiedBridgeRatios {
            own,
            of_reference,
            dim: d,
            _brand: PhantomData,
            _tags: PhantomData,
        })
    }

    /// Parallel variant of [`Self::evaluate_bridge`] for `Sync` target closures, producing
    /// bit-identical output.
    #[allow(dead_code, clippy::cast_precision_loss)]
    pub fn evaluate_bridge_par<EvalTag>(
        &self,
        eval_draws: &DrawFold<'brand, '_, EvalTag>,
        log_density: &(impl Fn(&[f64]) -> f64 + Sync),
        rng: &mut Substream,
    ) -> Option<CertifiedBridgeRatios<'brand, FitTag, EvalTag>>
    where
        EvalTag: sealed::DisjointFrom<FitTag>,
    {
        let d = self.mean.len();
        if eval_draws.dim != d {
            return None;
        }
        let own = own_log_ratios(self, eval_draws)?;
        if own.is_empty() {
            return None;
        }
        let n = eval_draws.len();
        let n_ref = REFERENCE_DRAWS * n;
        let draw_seed = rng.next_u64();
        let phase_key = Philox4x32::derive_phase_key(draw_seed, PhaseDomain::Pilot);
        let of_reference = if n_ref * d < PAR_WORK_THRESHOLD {
            let mut z_buf = vec![0.0_f64; d];
            let mut y_buf = vec![0.0_f64; d];
            let mut out = Vec::with_capacity(n_ref);
            for k in 0..n_ref {
                let mut sub = Substream::from_phase_key(phase_key, 0, k as u64);
                let log_q = self.draw_with_log_density_into(&mut sub, &mut z_buf, &mut y_buf);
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
                    let log_q = self.draw_with_log_density_into(&mut sub, &mut z_buf, &mut y_buf);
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
        Some(CertifiedBridgeRatios {
            own,
            of_reference,
            dim: d,
            _brand: PhantomData,
            _tags: PhantomData,
        })
    }
}

/// Bridge log-ratios certified to come from a frozen reference fitted on `FitTag` and evaluated
/// solely on a statically disjoint fold `EvalTag` (`EvalTag: DisjointFrom<FitTag>`) from the
/// exact same branded split `'brand`.
///
/// Private fields prevent calling [`Self::finish_bridge`] with uncertified or in-sample ratios.
#[derive(Debug)]
pub struct CertifiedBridgeRatios<'brand, FitTag, EvalTag>
where
    FitTag: sealed::SplitTag,
    EvalTag: sealed::DisjointFrom<FitTag>,
{
    own: Vec<Vec<f64>>,
    of_reference: Vec<f64>,
    dim: usize,
    _brand: InvariantBrand<'brand>,
    _tags: PhantomData<(FitTag, EvalTag)>,
}

/// Chunk size for deterministic `par_map` over reference draws so each worker reuses scratch
/// buffers with zero per-draw heap allocation and negligible Rayon scheduling overhead.
const PAR_DRAW_CHUNK: usize = 64;

/// Minimum `count * d` work threshold before spawning Rayon tasks in `basin_evidence`.
const PAR_WORK_THRESHOLD: usize = 16_384;

/// Compute `ln r = lp - reference.log_density(x)` for each chain in `eval_draws`, using zero-alloc
/// scratch buffers and deterministic chunked parallelism when work is large enough.
/// Returns `None` if any draw has a non-finite/invalid log-ratio or mismatched dimension.
fn own_log_ratios<'brand, FitTag, EvalTag>(
    reference: &PilotFrozenReference<'brand, FitTag>,
    eval_draws: &DrawFold<'brand, '_, EvalTag>,
) -> Option<Vec<Vec<f64>>>
where
    FitTag: sealed::SplitTag,
    EvalTag: sealed::DisjointFrom<FitTag>,
{
    let d = reference.mean.len();
    let total = eval_draws.len();
    if total == 0 || eval_draws.dim != d {
        return None;
    }
    if total * d < PAR_WORK_THRESHOLD {
        let mut z_buf = vec![0.0_f64; d];
        let mut out = Vec::with_capacity(eval_draws.draws.len());
        for (xs, lps) in eval_draws.draws.iter().zip(&eval_draws.log_density) {
            if xs.is_empty() {
                continue;
            }
            let mut chain_vals = Vec::with_capacity(xs.len());
            for (x, &lp) in xs.iter().zip(*lps) {
                if x.len() != d {
                    return None;
                }
                let log_q = reference.log_density_with_buf(x, &mut z_buf);
                chain_vals.push(checked_bridge_log_ratio(lp, log_q).ok()?);
            }
            out.push(chain_vals);
        }
        return Some(out);
    }
    let mut flat_refs: Vec<(&[f64], f64)> = Vec::with_capacity(total);
    let mut chain_lens: Vec<usize> = Vec::with_capacity(eval_draws.draws.len());
    for (xs, lps) in eval_draws.draws.iter().zip(&eval_draws.log_density) {
        if xs.is_empty() {
            continue;
        }
        chain_lens.push(xs.len());
        for (x, &lp) in xs.iter().zip(*lps) {
            if x.len() != d {
                return None;
            }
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

impl<FitTag, EvalTag> CertifiedBridgeRatios<'_, FitTag, EvalTag>
where
    FitTag: sealed::SplitTag,
    EvalTag: sealed::DisjointFrom<FitTag>,
{
    #[allow(clippy::cast_precision_loss)]
    fn bridge_value_and_lower(
        own: &[Vec<f64>],
        of_reference: &[f64],
        n_basins: usize,
    ) -> Option<(f64, f64)> {
        if own.is_empty() || of_reference.is_empty() {
            return None;
        }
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
        // with only a share of the probability.
        let value = c + mean_q(c) - mean_p(c);
        if !value.is_finite() {
            return None;
        }
        let level = ((4 * n_basins) as f64 / WRONG_DROP_PROBABILITY).ln();
        let lower = last_before(value, -1.0, |z| log_e_total(of_reference, z) < level);
        Some((value, lower))
    }

    /// Reject single-pilot bridges whose forward log-ratio median gap indicates severe support
    /// collapse (`median(own) - median(of_reference) > 15.0 + 0.5 * d`, or non-finite medians).
    #[allow(clippy::cast_precision_loss)]
    fn overlap_collapsed(own: &[Vec<f64>], of_reference: &[f64], dim: usize) -> bool {
        let pooled: Vec<f64> = own.iter().flatten().copied().collect();
        let Some(med_own) = finite_median(pooled) else {
            return true;
        };
        let mut ref_vals = of_reference.to_vec();
        let Some(med_ref) = stats::median(&mut ref_vals).filter(|v| v.is_finite()) else {
            return true;
        };
        let gap = med_own - med_ref;
        let max_gap = MAX_PILOT_BRIDGE_MEDIAN_GAP_BASE_NATS
            + MAX_PILOT_BRIDGE_MEDIAN_GAP_PER_DIM_NATS * (dim as f64);
        !gap.is_finite() || gap > max_gap
    }

    fn finish_value_and_lower(self, n_basins: usize) -> Option<(f64, f64)> {
        Self::bridge_value_and_lower(&self.own, &self.of_reference, n_basins)
    }

    /// Finish the bridge estimate and certified `effective = 1.0` upper bound
    /// (`DependentBasinEvidence.upperBet_one_valid`, `Numenomics/pudding#181`).
    #[allow(clippy::cast_precision_loss)]
    pub fn finish_bridge(self, n_basins: usize, cuts: u32) -> Option<LogMass> {
        self.finish_bridge_with_union_bound(n_basins, cuts, 1)
    }

    /// Finish a single-pilot / frozen-pilot bridge with a dimension-aware overlap-collapse sanity
    /// guard: rejects (`None`) degenerate bridges where
    /// `median(own) - median(of_reference) > 15.0 + 0.5 * d`, `upper - value > 25.0`, or any
    /// bound is non-finite.
    #[allow(clippy::cast_precision_loss)]
    fn finish_pilot_bridge_with_union_bound(
        self,
        n_basins: usize,
        cuts: u32,
        n_upper_choices: usize,
    ) -> Option<LogMass> {
        if Self::overlap_collapsed(&self.own, &self.of_reference, self.dim) {
            return None;
        }
        let mass = self.finish_bridge_with_union_bound(n_basins, cuts, n_upper_choices)?;
        if !mass.value.is_finite()
            || !mass.lower.is_finite()
            || !mass.upper.is_finite()
            || (mass.upper - mass.value) > MAX_PILOT_BRIDGE_UPPER_GAP_NATS
        {
            return None;
        }
        Some(mass)
    }

    #[allow(clippy::cast_precision_loss)]
    fn finish_bridge_with_union_bound(
        self,
        n_basins: usize,
        cuts: u32,
        n_upper_choices: usize,
    ) -> Option<LogMass> {
        if n_upper_choices == 0 {
            return None;
        }
        let Self {
            own, of_reference, ..
        } = self;
        let (value, lower) = Self::bridge_value_and_lower(&own, &of_reference, n_basins)?;
        // The draws themselves told how many to drop. Failing for the window that they chose takes
        // failing for one of all possible windows. These share the probability, `k` cuts with a
        // weight of `(1 - CUT) CUT^k` (`selected_window_evidence`, `geometric_levels_le`).
        let share = (1.0 - CUT).ln() + f64::from(cuts) * CUT.ln();
        let level = (2.0 * n_upper_choices as f64 / WRONG_DROP_PROBABILITY).ln() - share;
        // Strictly certified at `effective = 1.0` (`DependentBasinEvidence.upperBet_one_valid`):
        // never estimate ESS on `own` and never inflate exponent above `1.0`.
        let upper = last_before(value, 1.0, |z| log_e_basin(&of_reference, &own, z) < level);
        Some(LogMass {
            value,
            lower,
            upper,
        })
    }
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

/// Exact cancellation-resistant `ln((1 + e^s) / (1 + e^{s + b}))` for `b > 0`.
///
/// Algebraically cancels the linear `s` terms for `s >= 0.0` so extreme finite ratios (e.g.
/// `s = 1e20`, where `s + b` rounds to `s` in `f64`) preserve the exact `-b` penalty instead of
/// collapsing to `0.0`.
#[inline]
fn log_q_factor(s: f64, b: f64) -> f64 {
    if s >= 0.0 {
        -b + (-s).exp().ln_1p() - (-(s + b)).exp().ln_1p()
    } else if s >= -b {
        -(s + b) + s.exp().ln_1p() - (-(s + b)).exp().ln_1p()
    } else {
        s.exp().ln_1p() - (s + b).exp().ln_1p()
    }
}

/// Exact cancellation-resistant `ln((1 + e^s) / (e^{-b} + e^s)) = b + log_q_factor(s, b)`
/// for `b > 0`.
#[inline]
fn log_p_factor(s: f64, b: f64) -> f64 {
    if s >= 0.0 {
        (-s).exp().ln_1p() - (-(s + b)).exp().ln_1p()
    } else if s >= -b {
        -s + s.exp().ln_1p() - (-(s + b)).exp().ln_1p()
    } else {
        b + s.exp().ln_1p() - (s + b).exp().ln_1p()
    }
}

/// Certified dependent-chain evidence against `ln Z >= z` for the mass `Z` of a basin, given
/// `ln r` at draws from the frozen reference and at those of each chain in the basin, strictly at
/// `effective = 1.0` (`DependentBasinEvidence.upperBet_one_valid`, `upperTest_one_reject`,
/// `Numenomics/pudding#181`).
///
/// With `s = r / h`, `ln h = z + ln(n_q)` (`effective = 1`), and tilt `b > 0` (`a = e^{-b} ∈ (0, 1)`),
/// a draw from the reference contributes `(1 + s) / (1 + e^b s)` and one from the basin contributes
/// `(1 + s) / (e^{-b} + s)`, averaged in log-space (`scale = 1 / rs.len()`) per chain. Taking
/// `min_k` across chains preserves `EValue` even when chains sit in unmixed unequal-weight
/// sub-basins (`unmix_one_valid`, whereas `indepChains_unmixed_fails` refutes multiplying across
/// chains). Averaging over the fixed tilt grid [`UPPER_TILTS`] spares the choice of one.
/// Increases in `z`.
#[allow(clippy::cast_precision_loss)]
fn log_e_basin(of_reference: &[f64], own: &[Vec<f64>], z: f64) -> f64 {
    let log_h = z + (of_reference.len() as f64 / CERTIFIED_EFFECTIVE_DRAWS).ln();
    let mut ref_sums = [0.0_f64; UPPER_TILTS.len()];
    for &r in of_reference {
        let s = r - log_h;
        for (acc, &b) in ref_sums.iter_mut().zip(&UPPER_TILTS) {
            *acc += log_q_factor(s, b);
        }
    }
    let mut min_chains = [f64::INFINITY; UPPER_TILTS.len()];
    for rs in own {
        let mut chain_sums = [0.0_f64; UPPER_TILTS.len()];
        for &r in rs {
            let s = r - log_h;
            for (acc, &b) in chain_sums.iter_mut().zip(&UPPER_TILTS) {
                *acc += log_p_factor(s, b);
            }
        }
        let scale = CERTIFIED_EFFECTIVE_DRAWS / rs.len() as f64;
        for (m, &cs) in min_chains.iter_mut().zip(&chain_sums) {
            *m = m.min(scale * cs);
        }
    }
    let mut evidence = [0.0_f64; UPPER_TILTS.len()];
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
/// with offset `u` in `[0, 1)`: basin `i` with share `w_i` gets `n w_i` chains, rounded up or
/// down so that the expected number is exact. Basins without a mass get none.
///
/// Uncalibrated wide-interval basins (`!is_calibrated_mass`, i.e., `upper - lower > 35.0` or
/// non-finite bounds) are never allowed to starve well-calibrated basins: whenever at least one
/// basin is well-calibrated, the combined mass of all uncalibrated basins is capped so
/// calibrated basins receive at least `ceil(n_chains / 2) / n_chains` of the total weight, and
/// calibrated basins are placed contiguously before uncalibrated basins in the systematic
/// resampling CDF (mapped back to original basin indices) so interleaved basin orderings can
/// never starve calibrated basins for any `u` in `[0, 1)`.
///
/// All normalization subtracts `max_log_mass` before calling `log_sum_exp` / `exp` so large
/// common offsets (e.g., `1e16`) never suffer `x + ln(2) == x` cancellation.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn assign_chains(masses: &[Option<LogMass>], n_chains: usize, u: f64) -> Vec<usize> {
    if n_chains == 0 {
        return Vec::new();
    }
    let max_cal = masses
        .iter()
        .flatten()
        .filter(|&&m| is_calibrated_mass(m))
        .map(|m| m.value)
        .reduce(f64::max);
    let max_wide = masses
        .iter()
        .flatten()
        .filter(|&&m| !is_calibrated_mass(m) && m.value.is_finite())
        .map(|m| m.value)
        .reduce(f64::max);

    // Express every basin's effective log-weight relative to `anchor` before calling
    // `log_sum_exp` so huge common offsets (e.g., `1e16`) never lose `ln(k)` precision.
    // Place all calibrated basins contiguously ahead of uncalibrated basins so systematic
    // resampling over the CDF guarantees calibrated basins receive at least `ceil(n_chains / 2)`
    // chains regardless of slice interleaving or offset `u` in `[0, 1)`.
    let mut shifted: Vec<(usize, f64)> = Vec::new();
    let n_cal_min = n_chains.div_ceil(2);
    let n_cal_entries: usize;
    match (max_cal, max_wide) {
        (None, None) => return Vec::new(),
        (Some(mc), None) => {
            for (i, m) in masses.iter().enumerate() {
                if let Some(m) = m
                    && is_calibrated_mass(*m)
                {
                    shifted.push((i, m.value - mc));
                }
            }
            n_cal_entries = shifted.len();
        }
        (None, Some(mw)) => {
            for (i, m) in masses.iter().enumerate() {
                if let Some(m) = m
                    && m.value.is_finite()
                {
                    shifted.push((i, m.value - mw));
                }
            }
            n_cal_entries = 0;
        }
        (Some(mc), Some(mw)) => {
            for (i, m) in masses.iter().enumerate() {
                if let Some(m) = m
                    && is_calibrated_mass(*m)
                {
                    shifted.push((i, m.value - mc));
                }
            }
            n_cal_entries = shifted.len();
            let max_uncal = n_chains / 2;
            if max_uncal > 0 {
                let cal_rel: Vec<f64> = shifted.iter().map(|&(_, v)| v).collect();
                let wide_rel: Vec<f64> = masses
                    .iter()
                    .flatten()
                    .filter(|&&m| !is_calibrated_mass(m) && m.value.is_finite())
                    .map(|m| m.value - mw)
                    .collect();
                let log_z_cal = log_sum_exp(&cal_rel);
                let log_z_wide = log_sum_exp(&wide_rel);
                let log_cap_ratio = (max_uncal as f64 / n_cal_min as f64).ln();
                let wide_exceeds_cal = (mw - mc) + (log_z_wide - log_z_cal) > log_cap_ratio;
                for (i, m) in masses.iter().enumerate() {
                    let Some(m) = m else { continue };
                    if !is_calibrated_mass(*m) && m.value.is_finite() {
                        let v = if wide_exceeds_cal {
                            // Scale the uncalibrated group's total mass down to at most
                            // `max_uncal / n_cal_min` of `log_z_cal` relative to `mc` without
                            // subtracting huge raw offsets directly.
                            (m.value - mw) + (log_z_cal - log_z_wide) + log_cap_ratio
                        } else {
                            m.value - mc
                        };
                        if v.is_finite() {
                            shifted.push((i, v));
                        }
                    }
                }
            }
        }
    }
    if shifted.is_empty() {
        return Vec::new();
    }
    let Some(max_s) = shifted.iter().map(|&(_, v)| v).reduce(f64::max) else {
        return Vec::new();
    };
    let normalized: Vec<f64> = shifted.iter().map(|&(_, v)| v - max_s).collect();
    let total = log_sum_exp(&normalized);
    let mut assigned = Vec::with_capacity(n_chains);
    let mut cumulative = 0.0;
    let mut last = None;
    for (pos, (&(i, _), &nv)) in shifted.iter().zip(&normalized).enumerate() {
        cumulative += (nv - total).exp() * n_chains as f64;
        // Guard against 1-ULP underflow right at the end of the contiguous calibrated prefix
        // so `u` arbitrarily close to `1.0` still assigns at least `n_cal_min` calibrated chains.
        if n_cal_entries > 0 && pos + 1 == n_cal_entries {
            cumulative = cumulative.max(n_cal_min as f64);
        }
        while assigned.len() < n_chains && u < cumulative - assigned.len() as f64 {
            assigned.push(i);
        }
        if last.is_none_or(|(_, best)| nv > best) {
            last = Some((i, nv));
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
pub(crate) fn path_height(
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

    fn weigh_pair(
        draws_a: &[Vec<f64>],
        draws_b: &[Vec<f64>],
        lp: impl FnMut(&[f64]) -> f64,
        seed: u64,
    ) -> LogMass {
        weigh_chains(&[draws_a, draws_b], 1, lp, &mut rng(seed)).expect("enough draws")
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
            let per_chain = draws_to_weigh(d, 2) / 2;
            for seed in 0..5 {
                let mut r = rng(100 + seed);
                let a = gaussian(&mut r, per_chain, &mean, &l);
                let b = gaussian(&mut r, per_chain, &mean, &l);
                let m = weigh_pair(&a, &b, |x| gaussian_log_kernel(x, &mean, &l), seed);
                let truth = gaussian_log_mass(&l, d);
                assert!(
                    m.lower <= truth && truth <= m.upper && m.upper.is_finite(),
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
        let mut r = rng(1);
        let draws_a = gaussian(&mut r, 200, &origin, &unit);
        let draws_b = gaussian(&mut r, 200, &origin, &unit);
        let mapped_a: Vec<Vec<f64>> = draws_a
            .iter()
            .map(|z| linalg::mul_lower(&map, d, z))
            .collect();
        let mapped_b: Vec<Vec<f64>> = draws_b
            .iter()
            .map(|z| linalg::mul_lower(&map, d, z))
            .collect();
        let a = weigh_pair(
            &draws_a,
            &draws_b,
            |x| gaussian_log_kernel(x, &origin, &unit),
            7,
        );
        let b = weigh_pair(
            &mapped_a,
            &mapped_b,
            |x| gaussian_log_kernel(x, &origin, &map),
            7,
        );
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
        let mut draw_t4 = |n: usize| -> Vec<Vec<f64>> {
            (0..n)
                .map(|_| {
                    let s = (4.0 / (2.0 * sampling::gamma(&mut r, 2.0))).sqrt();
                    (0..d).map(|_| s * r.normal_f64()).collect()
                })
                .collect()
        };
        let (t4_a, t4_b) = (draw_t4(200), draw_t4(200));
        let m = weigh_pair(&t4_a, &t4_b, |x| -4.5 * (simd::dot(x, x) / 4.0).ln_1p(), 1);
        let truth = lgamma(2.0) - lgamma(4.5) + 2.5 * (4.0 * std::f64::consts::PI).ln();
        assert!(m.lower <= truth && truth <= m.upper && (m.value - truth).abs() < 0.5);
        // `y ~ N(x², 1)` over `x ~ N(0, 1)`.
        let mut draw_banana = |n: usize| -> Vec<Vec<f64>> {
            (0..n)
                .map(|_| {
                    let x = r.normal_f64();
                    vec![x, x * x + r.normal_f64()]
                })
                .collect()
        };
        let (banana_a, banana_b) = (draw_banana(200), draw_banana(200));
        let lp = |v: &[f64]| -0.5 * (v[0] * v[0] + (v[1] - v[0] * v[0]).powi(2));
        let m = weigh_pair(&banana_a, &banana_b, lp, 1);
        let truth = (2.0 * std::f64::consts::PI).ln();
        assert!(m.lower <= truth && truth <= m.upper && (m.value - truth).abs() < 0.5);
    }

    /// With 25 draws per fold in 20 dimensions the reference hardly overlaps the basin, and
    /// the estimate can be off by nats. The bounds must say so.
    #[test]
    fn too_few_draws_make_the_bounds_wide() {
        let d = 20;
        let (origin, l) = (vec![0.0; d], identity(d, 1.0));
        for seed in 0..20 {
            let mut r = rng(seed);
            let a = gaussian(&mut r, 25, &origin, &l);
            let b = gaussian(&mut r, 25, &origin, &l);
            let m = weigh_pair(&a, &b, |x| gaussian_log_kernel(x, &origin, &l), seed);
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
        let mut r = rng(5);
        let base_a = gaussian(&mut r, 150, &origin, &l);
        let base_b = gaussian(&mut r, 150, &origin, &l);
        let settled = weigh_pair(&base_a, &base_b, lp, 2);
        let truth = gaussian_log_mass(&l, d);

        // Two independent chains still drifting toward the peak across their window:
        // bounds still cover `truth` and widen dramatically relative to settled chains.
        let drift_chain = |src: &[Vec<f64>], tau: f64| -> Vec<Vec<f64>> {
            src.iter()
                .enumerate()
                .map(|(i, x)| {
                    #[allow(clippy::cast_precision_loss)]
                    let away = 12.0 * (-(i as f64) / tau).exp();
                    x.iter().map(|v| v + away).collect()
                })
                .collect()
        };
        let far_a = drift_chain(&base_a, 180.0);
        let far_b = drift_chain(&base_b, 180.0);
        let far_drift = weigh_pair(&far_a, &far_b, lp, 2);
        assert!(
            far_drift.lower <= truth && truth <= far_drift.upper,
            "{far_drift:?} vs {truth}"
        );
        assert!(
            far_drift.upper - far_drift.lower > 1.5 * (settled.upper - settled.lower)
                && far_drift.lower < settled.lower - 5.0,
            "far_drift={far_drift:?} vs settled={settled:?} truth={truth}"
        );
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
                        log_e_basin(&of_reference, &own, z),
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
            let mut half = DrawFold::<Pilot>::new(d);
            half.push(&draws, &levels);
            let reference = PilotFrozenReference::fit(&half).expect("fit reference");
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
        let mut r_main = rng(11);
        let main_a = gaussian(&mut r_main, 80, &main_mean, &l);
        let main_b = gaussian(&mut r_main, 80, &main_mean, &l);
        let mut r_trap = rng(12);
        let trap_a = gaussian(&mut r_trap, 80, &trap_mean, &l);
        let trap_b = gaussian(&mut r_trap, 80, &trap_mean, &l);
        for x in trap_a.iter().chain(&trap_b) {
            let main_lp = gaussian_log_kernel(x, &main_mean, &l);
            let trap_lp = -1e8 + gaussian_log_kernel(x, &trap_mean, &l);
            assert!(
                trap_lp > main_lp + 1e7,
                "trap component must dominate its sampled neighborhood: trap={trap_lp}, main={main_lp}"
            );
        }
        let main_m = weigh_pair(&main_a, &main_b, lp, 21);
        let trap_m = weigh_pair(&trap_a, &trap_b, lp, 22);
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

        // Single-chain deep dead trap WITHOUT an independent pilot returns `upper = +inf`
        // and must NOT certify `negligible()` (P1 single-chain boundary).
        let single_trap = weigh_chains(&[&trap_a], 2, lp, &mut rng(23)).expect("single trap");
        assert!(
            single_trap.upper.is_infinite() && single_trap.upper.is_sign_positive(),
            "single-chain log_mass without pilot must return +inf upper: {single_trap:?}"
        );
        assert_eq!(
            negligible(&[Some(main_m), Some(single_trap)]),
            [false, false]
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
        // `d = 64`, 2 chains of `260` draws -> `260 * 64 = 16_640 > PAR_WORK_THRESHOLD (16_384)`
        // and `n_ref * d = 66_560 > PAR_WORK_THRESHOLD`, exercising BOTH `own_log_ratios` and
        // `evaluate_bridge_par` Rayon paths with finite certified `upper`.
        let d = 64;
        let l = ridge(d, 25.0);
        let mean = vec![0.25; d];
        let mut r = rng(404);
        let draws_a = gaussian(&mut r, 260, &mean, &l);
        let draws_b = gaussian(&mut r, 260, &mean, &l);
        let levels_a: Vec<f64> = draws_a
            .iter()
            .map(|x| gaussian_log_kernel(x, &mean, &l))
            .collect();
        let levels_b: Vec<f64> = draws_b
            .iter()
            .map(|x| gaussian_log_kernel(x, &mean, &l))
            .collect();
        let chains = [
            Chain {
                draws: &draws_a,
                levels: &levels_a,
                cuts: 0,
            },
            Chain {
                draws: &draws_b,
                levels: &levels_b,
                cuts: 0,
            },
        ];
        let lp = |x: &[f64]| gaussian_log_kernel(x, &mean, &l);
        let serial = log_mass(&chains, 2, lp, &mut rng(56)).expect("serial");
        let parallel = log_mass_par(&chains, 2, lp, &mut rng(56)).expect("parallel");
        assert!(serial.upper.is_finite());
        assert_eq!(serial.value.to_bits(), parallel.value.to_bits());
        assert_eq!(serial.lower.to_bits(), parallel.lower.to_bits());
        assert_eq!(serial.upper.to_bits(), parallel.upper.to_bits());
    }

    #[test]
    fn log_mass_and_log_mass_par_are_bit_identical() {
        let d = 12;
        let l = ridge(d, 50.0);
        let mean = vec![0.5; d];
        let mut r = rng(303);
        let draws_a = gaussian(&mut r, 60, &mean, &l);
        let draws_b = gaussian(&mut r, 60, &mean, &l);
        let levels_a: Vec<f64> = draws_a
            .iter()
            .map(|x| gaussian_log_kernel(x, &mean, &l))
            .collect();
        let levels_b: Vec<f64> = draws_b
            .iter()
            .map(|x| gaussian_log_kernel(x, &mean, &l))
            .collect();
        let chains = [
            Chain {
                draws: &draws_a,
                levels: &levels_a,
                cuts: 0,
            },
            Chain {
                draws: &draws_b,
                levels: &levels_b,
                cuts: 0,
            },
        ];
        let lp = |x: &[f64]| gaussian_log_kernel(x, &mean, &l);
        let serial = log_mass(&chains, 2, lp, &mut rng(55)).expect("serial");
        let parallel = log_mass_par(&chains, 2, lp, &mut rng(55)).expect("parallel");
        assert!(serial.upper.is_finite());
        assert_eq!(serial.value.to_bits(), parallel.value.to_bits());
        assert_eq!(serial.lower.to_bits(), parallel.lower.to_bits());
        assert_eq!(serial.upper.to_bits(), parallel.upper.to_bits());
        // Single-chain uncertified fallback is also bit-identical between serial and parallel.
        let s1 = log_mass(&chains[..1], 2, lp, &mut rng(55)).expect("serial 1");
        let p1 = log_mass_par(&chains[..1], 2, lp, &mut rng(55)).expect("parallel 1");
        assert!(s1.upper.is_infinite() && s1.upper.is_sign_positive());
        assert_eq!(s1.value.to_bits(), p1.value.to_bits());
        assert_eq!(s1.lower.to_bits(), p1.lower.to_bits());
        assert_eq!(s1.upper.to_bits(), p1.upper.to_bits());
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

    /// Regression test for `#330` (`Numenomics/pudding#181`,
    /// `DependentBasinEvidence.upperBet_one_valid` / `upperBet_two_duplicated_fails`):
    ///
    /// 1. Duplicating a chain's draws (`k = 1, 2, 16, 256` copies) produces the exact same
    ///    `log_e_basin` (invariant to draw replication, strictly pinned to `effective = 1.0`).
    /// 2. A negatively-autocorrelated / alternating dependent sequence whose `bulk_ess` exceeds
    ///    `50` cannot inflate `log_e_basin` beyond the exact Lean `upperTest Q P 1 tilt Z`
    ///    (`effective = 1.0`) formula.
    /// 3. Directly reproduces the Lean 4 `n = 2` duplicated-chain counterexample
    ///    (`155382343 / 270536704 < 1` at `effective = 1` vs `822186199745 / 549755813888 > 1`
    ///    at `effective = 2`).
    #[test]
    fn duplicated_and_high_ess_dependent_draws_cannot_inflate_log_e_basin() {
        let mut r = rng(3301);
        let of_reference: Vec<f64> = (0..120).map(|_| -0.2 + 0.8 * r.normal_f64()).collect();
        let single = vec![-0.45_f64];

        // 1. Exact replication invariance: 1, 2, 16, 256 duplicated copies give identical evidence.
        for z in [-2.0, 0.0, 5.0, 12.0, 20.0] {
            let e1 = log_e_basin(&of_reference, std::slice::from_ref(&single), z);
            for mult in [2usize, 16, 256] {
                let dup = vec![single[0]; mult];
                let ek = log_e_basin(&of_reference, &[dup], z);
                assert!(
                    (ek - e1).abs() < 1e-12,
                    "replication x{mult} inflated log_e_basin at z={z}: {ek} vs {e1}"
                );
            }
        }

        // 2. High-ESS-looking alternating sequence (antithetic oscillations where `bulk_ess` >> 1):
        //    must equal the exact `effective = 1.0` Lean `upperTest Q P 1 tilt Z` value, NOT an
        //    ESS-inflated value.
        let high_ess_chain: Vec<f64> = (0..120)
            .map(|i| if i % 2 == 0 { -0.8 } else { 0.2 })
            .collect();
        assert!(
            effective_draws(&high_ess_chain) > 50.0,
            "expected high apparent ESS on alternating sequence, got {}",
            effective_draws(&high_ess_chain)
        );
        let z = 11.0;
        let got = log_e_basin(&of_reference, std::slice::from_ref(&high_ess_chain), z);
        // Independent exact Lean `upperTest Q P 1 tilt Z` computation at `effective = 1`.
        let n_q = of_reference.len() as f64;
        let n_p = high_ess_chain.len() as f64;
        let cap_z = z.exp();
        let mut expected_tilt_vals = Vec::with_capacity(UPPER_TILTS.len());
        for &b in &UPPER_TILTS {
            let a = (-b).exp();
            let c = a * cap_z * n_q; // effective = 1
            let log_q_prod: f64 = of_reference
                .iter()
                .map(|&lr| {
                    let ratio = lr.exp();
                    (1.0 - (1.0 - a) * (ratio / (ratio + c))).ln()
                })
                .sum();
            let log_p_mean: f64 = high_ess_chain
                .iter()
                .map(|&lr| {
                    let ratio = lr.exp();
                    (1.0 + (1.0 / a - 1.0) * (c / (ratio + c))).ln()
                })
                .sum::<f64>()
                / n_p;
            expected_tilt_vals.push(log_q_prod + log_p_mean);
        }
        let expected = log_mean_exp(&expected_tilt_vals);
        assert!(
            (got - expected).abs() < 1e-11,
            "log_e_basin={got} deviated from Lean upperTest(effective=1)={expected}"
        );
        // Also strictly bounded above by `max(UPPER_TILTS) - ln(UPPER_TILTS.len())` regardless of ESS.
        let hard_cap = UPPER_TILTS[UPPER_TILTS.len() - 1] - (UPPER_TILTS.len() as f64).ln();
        assert!(
            got <= hard_cap + 1e-12,
            "log_e_basin={got} exceeded effective=1 cap={hard_cap}"
        );

        // 3. Exact 4-point duplicated-chain witness from `DependentBasinEvidence.lean`:
        //    `q = (1/2, 1/2)`, `p = (1/256, 255/256)`, `r = (1/128, 255/128)`, `a = 1/64`, `Z = 1`.
        let probs_q = [0.5_f64, 0.5];
        let probs_p = [1.0 / 256.0, 255.0 / 256.0];
        let ratios = [1.0 / 128.0, 255.0 / 128.0];
        let a = 1.0 / 64.0_f64;
        let eval_expectation = |eff: f64| -> f64 {
            let c = a * 1.0 * 1.0 / eff;
            let mut sum = 0.0;
            for (iq, &pq) in probs_q.iter().enumerate() {
                let rq = ratios[iq];
                let qf = 1.0 - (1.0 - a) * (rq / (rq + c));
                for (ip, &pp) in probs_p.iter().enumerate() {
                    let rp = ratios[ip];
                    let pf = (1.0 + (1.0 / a - 1.0) * (c / (rp + c))).powf(eff);
                    sum += pq * pp * qf * pf;
                }
            }
            sum
        };
        let e_one = eval_expectation(1.0);
        let e_two = eval_expectation(2.0);
        assert!(
            (e_one - 155_382_343.0 / 270_536_704.0).abs() < 1e-12 && e_one < 1.0,
            "upperBet_one_duplicated_valid mismatch: {e_one}"
        );
        assert!(
            (e_two - 822_186_199_745.0 / 549_755_813_888.0).abs() < 1e-12 && e_two > 1.0,
            "upperBet_two_duplicated_fails mismatch: {e_two}"
        );
    }

    /// Regression test for `#330` (`unmix_one_valid` vs `indepChains_unmixed_fails`):
    ///
    /// 1. Under a 98/2 10-sigma barrier (`ln(0.98/0.02) ≈ 3.89 << NEGLIGIBLE_GAP_NATS = 15.0`),
    ///    neither an unmixed multi-chain basin (3 chains stuck in the 2% lobe, 1 in the 98% lobe)
    ///    nor the 2% lobe on its own falsely triggers `negligible()`.
    /// 2. Sticky/highly-autocorrelated chains (`AR(1)` with `phi = 0.98`, plus block-repeated
    ///    sticky draws) in an equal-mass mode never falsely trigger `negligible()`.
    #[test]
    fn missed_lobe_and_sticky_chain_do_not_falsely_trigger_negligible() {
        let d = 4;
        let l = identity(d, 1.0);
        let left = vec![-5.0, 0.0, 0.0, 0.0];
        let right = vec![5.0, 0.0, 0.0, 0.0];
        let w_left = 0.98_f64.ln();
        let w_right = 0.02_f64.ln();
        let lp_98_2 = |x: &[f64]| {
            log_add_exp(
                w_left + gaussian_log_kernel(x, &left, &l),
                w_right + gaussian_log_kernel(x, &right, &l),
            )
        };
        let truth_total = gaussian_log_mass(&l, d);
        let truth_minor = w_right + gaussian_log_mass(&l, d);

        // 1. 98/2 10-sigma barrier across 20 seeds: 0.0% false drops on both the unmixed
        //    multi-chain basin and the minor 2% lobe.
        let mut false_drops_unmixed = 0usize;
        let mut false_drops_minor = 0usize;
        for seed in 0..20_u64 {
            let mut r = rng(3302 + seed);
            let dom_chains = [
                gaussian(&mut r, 100, &left, &l),
                gaussian(&mut r, 100, &left, &l),
            ];
            let dom_slices: Vec<&[Vec<f64>]> = dom_chains.iter().map(Vec::as_slice).collect();
            let dom_m = weigh_chains(&dom_slices, 2, lp_98_2, &mut rng(4000 + seed))
                .expect("weigh dominant");

            // Unmixed basin: 3 chains in the 2% lobe, 1 chain in the 98% lobe.
            let unmixed_chains = [
                gaussian(&mut r, 100, &left, &l),
                gaussian(&mut r, 100, &right, &l),
                gaussian(&mut r, 100, &right, &l),
                gaussian(&mut r, 100, &right, &l),
            ];
            let unmixed_slices: Vec<&[Vec<f64>]> =
                unmixed_chains.iter().map(Vec::as_slice).collect();
            let unmixed_m = weigh_chains(&unmixed_slices, 2, lp_98_2, &mut rng(5000 + seed))
                .expect("weigh unmixed");
            assert!(
                unmixed_m.lower <= truth_total && truth_total <= unmixed_m.upper,
                "seed {seed}: unmixed bounds violated truth {truth_total}: {unmixed_m:?}"
            );
            false_drops_unmixed += usize::from(negligible(&[Some(dom_m), Some(unmixed_m)])[1]);

            // Minor 2% lobe alone (true gap ~3.89 nats << 15.0): must never be dropped.
            let minor_chains = [
                gaussian(&mut r, 100, &right, &l),
                gaussian(&mut r, 100, &right, &l),
            ];
            let minor_slices: Vec<&[Vec<f64>]> = minor_chains.iter().map(Vec::as_slice).collect();
            let minor_m = weigh_chains(&minor_slices, 2, lp_98_2, &mut rng(6000 + seed))
                .expect("weigh minor");
            assert!(
                truth_minor <= minor_m.upper,
                "seed {seed}: minor upper violated truth {truth_minor}: {minor_m:?}"
            );
            false_drops_minor += usize::from(negligible(&[Some(dom_m), Some(minor_m)])[1]);
        }
        assert_eq!(
            false_drops_unmixed, 0,
            "unmixed 98/2 basin suffered false drops"
        );
        assert_eq!(false_drops_minor, 0, "minor 2% lobe suffered false drops");

        // 2. Sticky AR(1) / block-repeated chain in an equal-mass mode (50/50 separated by 10σ):
        //    must NEVER falsely drop even when chains barely move between transitions.
        let lp_equal = |x: &[f64]| {
            log_add_exp(
                gaussian_log_kernel(x, &left, &l),
                gaussian_log_kernel(x, &right, &l),
            )
        };
        let truth_mode = gaussian_log_mass(&l, d);
        let sticky_ar1 = |r: &mut Substream, center: &[f64], n: usize, phi: f64| -> Vec<Vec<f64>> {
            let sd = (1.0 - phi * phi).sqrt();
            let mut cur: Vec<f64> = (0..d).map(|_| r.normal_f64()).collect();
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                for v in &mut cur {
                    *v = phi * *v + sd * r.normal_f64();
                }
                out.push(cur.iter().zip(center).map(|(c, m)| c + m).collect());
            }
            out
        };
        for seed in 0..10_u64 {
            let mut r = rng(7000 + seed);
            let good_chains = [
                gaussian(&mut r, 120, &left, &l),
                gaussian(&mut r, 120, &left, &l),
            ];
            let sticky_chains = [
                sticky_ar1(&mut r, &right, 120, 0.98),
                sticky_ar1(&mut r, &right, 120, 0.98),
            ];
            let good_slices: Vec<&[Vec<f64>]> = good_chains.iter().map(Vec::as_slice).collect();
            let sticky_slices: Vec<&[Vec<f64>]> = sticky_chains.iter().map(Vec::as_slice).collect();
            let good_m =
                weigh_chains(&good_slices, 2, lp_equal, &mut rng(8000 + seed)).expect("weigh good");
            if let Some(sticky_m) = weigh_chains(&sticky_slices, 2, lp_equal, &mut rng(9000 + seed))
            {
                assert!(
                    truth_mode <= sticky_m.upper,
                    "seed {seed}: sticky chain upper {sticky_m:?} below mode mass {truth_mode}"
                );
                assert_eq!(
                    negligible(&[Some(good_m), Some(sticky_m)]),
                    [false, false],
                    "seed {seed}: sticky equal-mass mode was falsely dropped"
                );
            }
        }
    }

    /// Regression test for `#330`: under strictly `effective = 1.0`, a genuinely negligible trap
    /// basin separated from the dominant mode is still cleanly detected and dropped under BOTH
    /// cross-chain split cross-fitting (`splitChainCrossFit_from_prod_evalue`) and explicit
    /// pilot-frozen weighing (`pilotFrozen_from_prod_evalue`), while a non-negligible basin
    /// (`gap < NEGLIGIBLE_GAP_NATS = 15.0`, e.g. `10^-6` mass = `13.82` nats) is retained.
    #[test]
    fn truly_negligible_basin_is_dropped_under_effective_one_and_pilot_frozen() {
        for d in [4usize, 12] {
            let l = identity(d, 1.0);
            let mut main_mean = vec![0.0; d];
            let mut trap_mean = vec![0.0; d];
            main_mean[0] = 0.0;
            trap_mean[0] = 14.0;

            // Truly negligible trap: gap = 30.0 nats (`exp(-30) ≈ 9.36e-14 << exp(-15) < 3.1e-7`).
            let gap = 30.0;
            let lp = |x: &[f64]| {
                log_add_exp(
                    gaussian_log_kernel(x, &main_mean, &l),
                    -gap + gaussian_log_kernel(x, &trap_mean, &l),
                )
            };
            let n_per_chain = draws_to_weigh(d, 2) / 2;
            for seed in 0..5_u64 {
                let mut r = rng(3310 + 100 * d as u64 + seed);
                // 1. Cross-chain split cross-fitting (`log_mass` with 2 independent chains).
                let main_a = gaussian(&mut r, n_per_chain, &main_mean, &l);
                let main_b = gaussian(&mut r, n_per_chain, &main_mean, &l);
                let trap_a = gaussian(&mut r, n_per_chain, &trap_mean, &l);
                let trap_b = gaussian(&mut r, n_per_chain, &trap_mean, &l);
                let main_m = weigh_chains(&[&main_a, &main_b], 2, lp, &mut rng(3320 + seed))
                    .expect("weigh main");
                let trap_m = weigh_chains(&[&trap_a, &trap_b], 2, lp, &mut rng(3330 + seed))
                    .expect("weigh trap");
                assert!(trap_m.upper.is_finite());
                assert_eq!(
                    negligible(&[Some(main_m), Some(trap_m)]),
                    [false, true],
                    "d={d} seed={seed}: cross-chain effective=1 failed to drop -30 nat trap: main={main_m:?}, trap={trap_m:?}"
                );

                // 2. Explicit pilot-frozen weighing (`log_mass_pilot_frozen`):
                //    independent pilot draws freeze the reference, disjoint eval draws score it.
                let levels_of =
                    |xs: &[Vec<f64>]| -> Vec<f64> { xs.iter().map(|x| lp(x)).collect() };
                let (m_lp_a, m_lp_b) = (levels_of(&main_a), levels_of(&main_b));
                let (t_lp_a, t_lp_b) = (levels_of(&trap_a), levels_of(&trap_b));
                let main_pf = log_mass_pilot_frozen(
                    &[Chain {
                        draws: &main_a,
                        levels: &m_lp_a,
                        cuts: 0,
                    }],
                    &[Chain {
                        draws: &main_b,
                        levels: &m_lp_b,
                        cuts: 0,
                    }],
                    2,
                    lp,
                    &mut rng(3340 + seed),
                )
                .expect("pilot-frozen main");
                let trap_pf = log_mass_pilot_frozen(
                    &[Chain {
                        draws: &trap_a,
                        levels: &t_lp_a,
                        cuts: 0,
                    }],
                    &[Chain {
                        draws: &trap_b,
                        levels: &t_lp_b,
                        cuts: 0,
                    }],
                    2,
                    lp,
                    &mut rng(3350 + seed),
                )
                .expect("pilot-frozen trap");
                assert_eq!(
                    negligible(&[Some(main_pf), Some(trap_pf)]),
                    [false, true],
                    "d={d} seed={seed}: pilot-frozen effective=1 failed to drop -30 nat trap: main={main_pf:?}, trap={trap_pf:?}"
                );
            }
        }

        // Borderline 1e-6 mass basin (`gap = ln(1e6) ≈ 13.82 < NEGLIGIBLE_GAP_NATS = 15.0`):
        // must NOT be dropped under `NEGLIGIBLE_GAP_NATS = 15.0`.
        let d = 4;
        let l = identity(d, 1.0);
        let main_mean = vec![0.0; d];
        let border_mean = vec![14.0, 0.0, 0.0, 0.0];
        let lp_border = |x: &[f64]| {
            log_add_exp(
                gaussian_log_kernel(x, &main_mean, &l),
                (1e-6_f64).ln() + gaussian_log_kernel(x, &border_mean, &l),
            )
        };
        let mut r = rng(3399);
        let main_a = gaussian(&mut r, 120, &main_mean, &l);
        let main_b = gaussian(&mut r, 120, &main_mean, &l);
        let bord_a = gaussian(&mut r, 120, &border_mean, &l);
        let bord_b = gaussian(&mut r, 120, &border_mean, &l);
        let main_m = weigh_chains(&[&main_a, &main_b], 2, lp_border, &mut rng(3400)).unwrap();
        let bord_m = weigh_chains(&[&bord_a, &bord_b], 2, lp_border, &mut rng(3401)).unwrap();
        assert_eq!(
            negligible(&[Some(main_m), Some(bord_m)]),
            [false, false],
            "1e-6 mass basin (< 15 nat threshold) must not be dropped"
        );
    }

    /// Regression test for `#330` (`crossfit_reference_bias_counterexample`):
    ///
    /// Verifies both layers of zero-bypass reference/evaluation separation:
    /// 1. Compile-time typestate (also verified via `compile_fail` doctests on
    ///    `with_pilot_eval_split`): invariant `'brand` + irreflexive `sealed::DisjointFrom`
    ///    prevents both same-fold evaluation and cross-split `split(X, Y)` / `split(Y, X)` pairing.
    /// 2. Runtime pairwise anti-aliasing across ALL chains (both `draws` and `levels`) in BOTH
    ///    `with_pilot_eval_split` / `log_mass_pilot_frozen` AND `with_cross_fit_split` /
    ///    `log_mass`: identical or partially overlapping slices are rejected (`None`), while
    ///    genuinely disjoint slices succeed.
    /// 3. External frozen Student-`t` pilot (`log_mass_frozen_t_pilot`) certifies a single chain
    ///    without touching any evaluation draw to fit the reference.
    #[test]
    fn typestate_prevents_in_sample_reference_evaluation() {
        fn assert_disjoint_pair<Fit: sealed::SplitTag, EvalT: sealed::DisjointFrom<Fit>>() {}
        assert_disjoint_pair::<FoldA, FoldB>();
        assert_disjoint_pair::<FoldB, FoldA>();
        assert_disjoint_pair::<Pilot, Eval>();
        assert_disjoint_pair::<ExternalPilot, Eval>();

        let d = 4;
        let l = identity(d, 1.0);
        let mean = vec![0.0; d];
        let lp = |x: &[f64]| gaussian_log_kernel(x, &mean, &l);
        let draws = gaussian(&mut rng(3501), 100, &mean, &l);
        let levels: Vec<f64> = draws.iter().map(|x| lp(x)).collect();

        // Bypass A1: identical slice passed to `with_pilot_eval_split` / `log_mass_pilot_frozen`.
        let same_chain = [Chain {
            draws: &draws,
            levels: &levels,
            cuts: 0,
        }];
        assert!(
            with_pilot_eval_split(&same_chain, &same_chain, |_, _| ()).is_none(),
            "with_pilot_eval_split must reject identical slices"
        );
        assert!(
            log_mass_pilot_frozen(&same_chain, &same_chain, 2, lp, &mut rng(3502)).is_none(),
            "log_mass_pilot_frozen must reject identical slices"
        );

        // Bypass A2: partially overlapping slices (`0..60` vs `40..100`) in pilot/eval split.
        let overlap_a = Chain {
            draws: &draws[..60],
            levels: &levels[..60],
            cuts: 0,
        };
        let overlap_b = Chain {
            draws: &draws[40..],
            levels: &levels[40..],
            cuts: 0,
        };
        assert!(
            with_pilot_eval_split(&[overlap_a], &[overlap_b], |_, _| ()).is_none(),
            "with_pilot_eval_split must reject overlapping slices"
        );
        assert!(
            log_mass_pilot_frozen(&[overlap_a], &[overlap_b], 2, lp, &mut rng(3503)).is_none(),
            "log_mass_pilot_frozen must reject overlapping slices"
        );

        // Bypass A3: identical or partially overlapping `Chain` entries in multi-chain parity
        // `with_cross_fit_split` / `log_mass` (both across folds and within the same fold!).
        assert!(
            with_cross_fit_split(&[same_chain[0], same_chain[0]], |_, _| ()).is_none(),
            "with_cross_fit_split must reject identical chains"
        );
        assert!(
            log_mass(&[same_chain[0], same_chain[0]], 2, lp, &mut rng(3505)).is_none(),
            "log_mass must reject aliased multi-chain parity inputs"
        );
        assert!(
            with_cross_fit_split(&[overlap_a, overlap_b], |_, _| ()).is_none(),
            "with_cross_fit_split must reject partially overlapping chains"
        );
        assert!(
            log_mass(&[overlap_a, overlap_b], 2, lp, &mut rng(3506)).is_none(),
            "log_mass must reject partially overlapping multi-chain parity inputs"
        );
        // Overlapping `levels` with disjoint `draws` must also be rejected.
        let fresh_draws = gaussian(&mut rng(3507), 60, &mean, &l);
        let shared_levels_chain = Chain {
            draws: &fresh_draws,
            levels: &levels[..60],
            cuts: 0,
        };
        assert!(
            with_cross_fit_split(&[overlap_a, shared_levels_chain], |_, _| ()).is_none(),
            "with_cross_fit_split must reject overlapping levels slices"
        );

        // Disjoint slices (`0..50` vs `50..100`) succeed inside the branded scope and cover truth.
        let disjoint_a = [Chain {
            draws: &draws[..50],
            levels: &levels[..50],
            cuts: 0,
        }];
        let disjoint_b = [Chain {
            draws: &draws[50..],
            levels: &levels[50..],
            cuts: 0,
        }];
        let m = with_pilot_eval_split(&disjoint_a, &disjoint_b, |pilot_fold, eval_fold| {
            let frozen = PilotFrozenReference::fit(&pilot_fold)?;
            frozen
                .evaluate_bridge(&eval_fold, &mut { lp }, &mut rng(3504))?
                .finish_bridge(2, 0)
        })
        .flatten()
        .expect("disjoint branded pilot-frozen bridge");
        let truth = gaussian_log_mass(&l, d);
        assert!(
            m.lower <= truth && truth <= m.upper && m.upper.is_finite(),
            "disjoint pilot-frozen bounds failed: {m:?} vs {truth}"
        );

        // External frozen Student-t pilot certifies even a single evaluation chain cleanly.
        let m_ext = log_mass_frozen_t_pilot(
            &mean,
            &l,
            MAX_REFERENCE_DOF,
            &disjoint_b,
            2,
            1,
            lp,
            &mut rng(3508),
        )
        .expect("external frozen t pilot");
        assert!(
            m_ext.lower <= truth && truth <= m_ext.upper && m_ext.upper.is_finite(),
            "external frozen t pilot bounds failed: {m_ext:?} vs {truth}"
        );
        // Zero pilot choices is invalid.
        assert!(
            log_mass_frozen_t_pilot(
                &mean,
                &l,
                MAX_REFERENCE_DOF,
                &disjoint_b,
                2,
                0,
                lp,
                &mut rng(3509),
            )
            .is_none()
        );

        // Cross-chain split places disjoint chains into FoldA and FoldB with zero slice overlap.
        let c0 = gaussian(&mut rng(3510), 40, &mean, &l);
        let c1 = gaussian(&mut rng(3511), 40, &mean, &l);
        let c2 = gaussian(&mut rng(3512), 40, &mean, &l);
        let l0: Vec<f64> = c0.iter().map(|x| lp(x)).collect();
        let l1: Vec<f64> = c1.iter().map(|x| lp(x)).collect();
        let l2: Vec<f64> = c2.iter().map(|x| lp(x)).collect();
        let multi = [
            Chain {
                draws: &c0,
                levels: &l0,
                cuts: 0,
            },
            Chain {
                draws: &c1,
                levels: &l1,
                cuts: 0,
            },
            Chain {
                draws: &c2,
                levels: &l2,
                cuts: 0,
            },
        ];
        with_cross_fit_split(&multi, |fold_a, fold_b| {
            assert_eq!(fold_a.draws.len(), 2);
            assert_eq!(fold_b.draws.len(), 1);
            for a in &fold_a.draws {
                for b in &fold_b.draws {
                    assert!(!slices_overlap(a, b));
                }
            }
        })
        .expect("cross-chain split");
    }

    /// Regression test for Astra P1 #4: extreme finite log-ratios (`s = 1e20`, `s = 1e100`)
    /// must preserve the exact `-b` reference penalty and `0.0` chain gain without catastrophic
    /// `s - (s + b) -> 0` cancellation, and match exact closed-form values at `0`, `-b/2`,
    /// `-1e20`, and `-inf`.
    #[test]
    fn extreme_finite_ratio_preserves_exact_tilt_penalty() {
        for &b in &UPPER_TILTS {
            for &s_big in &[1e20_f64, 1e100_f64] {
                let qf = log_q_factor(s_big, b);
                let pf = log_p_factor(s_big, b);
                assert!(
                    (qf + b).abs() < 1e-12,
                    "log_q_factor({s_big:e}, {b}) = {qf}, expected {}",
                    -b
                );
                assert!(
                    pf.abs() < 1e-12,
                    "log_p_factor({s_big:e}, {b}) = {pf}, expected 0.0"
                );
            }
            // Exact midpoint `s = -b/2`: `log_q_factor = -b/2`, `log_p_factor = +b/2`.
            assert!((log_q_factor(-0.5 * b, b) + 0.5 * b).abs() < 1e-12);
            assert!((log_p_factor(-0.5 * b, b) - 0.5 * b).abs() < 1e-12);
            // At `s = 0.0`: `ln(2 / (1 + e^b)) = -b + ln(2) - ln(1 + e^{-b})`.
            let expected_q0 = -b + std::f64::consts::LN_2 - (-b).exp().ln_1p();
            let expected_p0 = std::f64::consts::LN_2 - (-b).exp().ln_1p();
            assert!((log_q_factor(0.0, b) - expected_q0).abs() < 1e-12);
            assert!((log_p_factor(0.0, b) - expected_p0).abs() < 1e-12);
            // Far negative (`s = -1e20`, `s = -inf`): `log_q_factor = 0`, `log_p_factor = +b`.
            for &s_neg in &[-1e20_f64, f64::NEG_INFINITY] {
                assert!(log_q_factor(s_neg, b).abs() < 1e-12);
                assert!((log_p_factor(s_neg, b) - b).abs() < 1e-12);
            }
        }
        // End-to-end `log_e_basin` check: 1 reference draw at `r = 1e20` (so `s = 1e20`) and
        // 1 chain draw at `r = -1e20` (so `log_p_factor = +b`): the `-b` reference penalty and
        // `+b` chain gain MUST cancel to `0.0` (log E = 0, E = 1), NOT inflate to `+b`!
        let e = log_e_basin(&[1e20_f64], &[vec![-1e20_f64]], 0.0);
        assert!(
            e.abs() < 1e-11,
            "extreme finite reference ratio failed to cancel +b chain gain: log_e_basin={e}"
        );
    }

    /// Regression test for Astra P2 #5: ragged draw dimensions (shorter or longer than `d`, or
    /// empty `d = 0`) must return `None` across every public entry point instead of silently
    /// truncating or reusing scratch coordinates.
    #[test]
    fn ragged_draw_dimensions_return_none() {
        let d = 4;
        let l = identity(d, 1.0);
        let mean = vec![0.0; d];
        let lp = |x: &[f64]| gaussian_log_kernel(x, &mean, &l);
        let mut r = rng(3601);
        let good_a = gaussian(&mut r, 30, &mean, &l);
        let good_b = gaussian(&mut r, 30, &mean, &l);
        let levels_a: Vec<f64> = good_a.iter().map(|x| lp(x)).collect();
        let levels_b: Vec<f64> = good_b.iter().map(|x| lp(x)).collect();

        for bad_draw in [vec![0.0; d - 1], vec![0.0; d + 1], Vec::new()] {
            let mut ragged = good_b.clone();
            ragged[15] = bad_draw;
            let chain_good = Chain {
                draws: &good_a,
                levels: &levels_a,
                cuts: 0,
            };
            let chain_ragged = Chain {
                draws: &ragged,
                levels: &levels_b,
                cuts: 0,
            };
            assert!(log_mass(&[chain_good, chain_ragged], 2, lp, &mut rng(3602)).is_none());
            assert!(log_mass_par(&[chain_good, chain_ragged], 2, lp, &mut rng(3602)).is_none());
            assert!(log_mass(&[chain_ragged], 2, lp, &mut rng(3602)).is_none());
            assert!(
                log_mass_pilot_frozen(&[chain_good], &[chain_ragged], 2, lp, &mut rng(3602))
                    .is_none()
            );
            assert!(
                log_mass_pilot_frozen(&[chain_ragged], &[chain_good], 2, lp, &mut rng(3602))
                    .is_none()
            );
            assert!(
                log_mass_frozen_t_pilot(
                    &mean,
                    &l,
                    MAX_REFERENCE_DOF,
                    &[chain_ragged],
                    2,
                    1,
                    lp,
                    &mut rng(3602),
                )
                .is_none()
            );
        }
    }

    /// Regression test for `#397` Part 2 (cross-basin Meng-Wong bridge explosion):
    /// 1. Pairing draws from a `-32`-nat trap far away from the true mode's frozen Student-`t`
    ///    (or empirical) pilot collapses bridge overlap
    ///    (`median(own) - median(ref) > 15.0 + 0.5 * d` and exploding `upper - value > 25.0`),
    ///    so `log_mass_frozen_t_pilot` and `log_mass_pilot_frozen` MUST fail closed (`None`)
    ///    instead of inflating the trap above the true mode.
    /// 2. `assign_chains` MUST never allow an uncalibrated wide-interval basin
    ///    (`upper - value > 25.0`, `upper - lower > 35.0`, or `upper = +inf`) to starve a
    ///    well-calibrated basin, even when the uncalibrated basin carries a wildly inflated
    ///    point estimate.
    #[test]
    fn cross_basin_pilot_bridge_is_rejected_and_assign_chains_protects_calibrated_basins() {
        for (d, shift) in [(12_usize, 100.0_f64), (42, 45.0)] {
            let l = identity(d, 1.0);
            let true_mean = vec![0.0; d];
            let mut trap_mean = vec![0.0; d];
            trap_mean[0] = shift;
            let lp = |x: &[f64]| {
                log_add_exp(
                    gaussian_log_kernel(x, &true_mean, &l),
                    -32.0 + gaussian_log_kernel(x, &trap_mean, &l),
                )
            };
            let mut r = rng(3970 + d as u64);
            let n_draws = draws_to_weigh(d, 2) / 2;
            let trap_draws = gaussian(&mut r, n_draws, &trap_mean, &l);
            let trap_levels: Vec<f64> = trap_draws.iter().map(|x| lp(x)).collect();
            let true_draws = gaussian(&mut r, n_draws, &true_mean, &l);
            let true_levels: Vec<f64> = true_draws.iter().map(|x| lp(x)).collect();
            let trap_chain = [Chain {
                draws: &trap_draws,
                levels: &trap_levels,
                cuts: 0,
            }];
            let true_chain = [Chain {
                draws: &true_draws,
                levels: &true_levels,
                cuts: 0,
            }];

            // Cross-basin frozen Student-t pilot (true mode's pilot applied to trap draws) MUST fail
            // closed (`None`) instead of returning an inflated Meng-Wong estimate.
            assert!(
                log_mass_frozen_t_pilot(
                    &true_mean,
                    &l,
                    MAX_REFERENCE_DOF,
                    &trap_chain,
                    2,
                    1,
                    lp,
                    &mut rng(3971 + d as u64),
                )
                .is_none(),
                "d={d}: cross-basin frozen Student-t pilot must reject overlap-collapsed bridge"
            );
            // Cross-basin empirical pilot-frozen bridge MUST also fail closed (`None`).
            assert!(
                log_mass_pilot_frozen(&true_chain, &trap_chain, 2, lp, &mut rng(3972 + d as u64))
                    .is_none(),
                "d={d}: cross-basin empirical pilot-frozen bridge must reject overlap-collapsed bridge"
            );
            // Positive control: matching same-basin pilot succeeds and covers true trap mass.
            let trap_same_pilot = log_mass_frozen_t_pilot(
                &trap_mean,
                &l,
                MAX_REFERENCE_DOF,
                &trap_chain,
                2,
                1,
                lp,
                &mut rng(3973 + d as u64),
            )
            .expect("same-basin frozen pilot must succeed");
            let trap_truth = -32.0 + gaussian_log_mass(&l, d);
            assert!(
                trap_same_pilot.lower <= trap_truth + 32.0
                    && trap_truth <= trap_same_pilot.upper
                    && trap_same_pilot.upper - trap_same_pilot.value
                        <= MAX_PILOT_BRIDGE_UPPER_GAP_NATS,
                "d={d}: same-basin pilot mass unexpected: {trap_same_pilot:?}"
            );
        }

        // `assign_chains` protection: an inflated wide-interval trap (`+10.01` above true mode,
        // `100.4`-nat CI width) or uncertified single-chain basin (`upper = +inf`) MUST NEVER
        // starve a well-calibrated multi-explorer basin.
        let exploded_trap = Some(LogMass {
            value: 10.01,
            lower: -10.0,
            upper: 90.4,
        });
        let exploded_trap_high_lower = Some(LogMass {
            value: 10.01,
            lower: 0.5,
            upper: 100.9,
        });
        let uncertified_single = Some(LogMass {
            value: 25.0,
            lower: -10.0,
            upper: f64::INFINITY,
        });
        let calibrated_true = Some(LogMass {
            value: 0.0,
            lower: -1.5,
            upper: 1.5,
        });
        for u in [0.01, 0.25, 0.5, 0.75, 0.99] {
            let with_exploded = assign_chains(&[exploded_trap, calibrated_true], 4, u);
            let true_chains = with_exploded.iter().filter(|&&b| b == 1).count();
            assert!(
                true_chains >= 2,
                "wide-interval basin starved well-calibrated basin at u={u}: {with_exploded:?}"
            );
            let with_uncert = assign_chains(&[uncertified_single, calibrated_true], 4, u);
            let true_chains_uncert = with_uncert.iter().filter(|&&b| b == 1).count();
            assert!(
                true_chains_uncert >= 2,
                "uncertified +inf basin starved well-calibrated basin at u={u}: {with_uncert:?}"
            );
            let with_high_lower = assign_chains(&[exploded_trap_high_lower, calibrated_true], 4, u);
            let true_chains_hi = with_high_lower.iter().filter(|&&b| b == 1).count();
            assert!(
                true_chains_hi >= 2,
                "wide-interval basin with high lower bound starved calibrated basin at u={u}: {with_high_lower:?}"
            );
            // Odd `n_chains` (especially `n_chains = 1`) must also never starve calibrated basins.
            assert_eq!(
                assign_chains(&[exploded_trap, calibrated_true], 1, u),
                vec![1],
                "n_chains=1 must never starve calibrated basin at u={u}"
            );
            let three_chains = assign_chains(&[exploded_trap, calibrated_true], 3, u);
            assert!(
                three_chains.iter().filter(|&&b| b == 1).count() >= 2,
                "n_chains=3 must reserve ceil(3/2)=2 chains for calibrated basin at u={u}: {three_chains:?}"
            );
        }
        // High-D certified basin (`upper - lower = 30.1 <= 35.0`, `upper - value = 27.8`) must
        // remain calibrated so a lower-mass trap cannot cap it to 50%.
        let high_d_true = LogMass {
            value: -723.76,
            lower: -726.08,
            upper: -695.96,
        };
        let lower_trap = Some(LogMass {
            value: -750.30,
            lower: -751.67,
            upper: -737.02,
        });
        assert!(is_calibrated_mass(high_d_true));
        assert_eq!(
            assign_chains(&[lower_trap, Some(high_d_true)], 4, 0.5),
            vec![1; 4]
        );
        // Fallback when NO basin is calibrated: still allocates `n_chains` gracefully.
        let fallback = assign_chains(&[exploded_trap, uncertified_single], 4, 0.5);
        assert_eq!(fallback.len(), 4);
    }

    /// Regression test for Astra R1 P1 #2: a legitimate single-mode 64D Gaussian `N(0, I)`
    /// weighed against a centered Student-`t` pilot (`df = 8`, `L = 1.5 I`) produces a natural
    /// high-dimensional forward median gap (~18.6 nats) and MUST NOT be falsely rejected by the
    /// dimension-aware overlap guard (`15.0 + 0.5 * d = 47.0` at `d = 64`).
    #[test]
    fn high_dim_single_mode_t_pilot_is_not_falsely_rejected() {
        let d = 64;
        let l_target = identity(d, 1.0);
        let l_pilot = identity(d, 1.5);
        let mean = vec![0.0; d];
        let lp = |x: &[f64]| gaussian_log_kernel(x, &mean, &l_target);
        let mut r = rng(4001);
        let draws = gaussian(&mut r, 120, &mean, &l_target);
        let levels: Vec<f64> = draws.iter().map(|x| lp(x)).collect();
        let chain = [Chain {
            draws: &draws,
            levels: &levels,
            cuts: 0,
        }];
        let mass = log_mass_frozen_t_pilot(
            &mean,
            &l_pilot,
            MAX_REFERENCE_DOF,
            &chain,
            1,
            1,
            lp,
            &mut rng(4002),
        )
        .expect("64D single-mode N(0, I) vs centered t_8(0, 1.5 I) must NOT be rejected");
        let truth = gaussian_log_mass(&l_target, d);
        assert!(
            mass.lower <= truth && truth <= mass.upper,
            "64D pilot bounds failed to cover truth {truth}: {mass:?}"
        );
        assert!(
            mass.upper - mass.value <= MAX_PILOT_BRIDGE_UPPER_GAP_NATS,
            "64D pilot upper gap unexpectedly wide: {mass:?}"
        );
    }

    /// Regression test for Astra R1 P2 #1: `assign_chains` subtracts `max_log_mass` before
    /// `log_sum_exp` / `exp` so huge common offsets (`1e16`) avoid `1e16 + ln(2) == 1e16`
    /// cancellation across `n_chains = 2, 4, 8`, and all-nonfinite inputs return empty.
    #[test]
    fn assign_chains_handles_nonfinite_and_extreme_1e16_offsets() {
        let nonfinite = [
            None,
            Some(LogMass {
                value: f64::NAN,
                lower: -1.0,
                upper: 1.0,
            }),
            Some(LogMass {
                value: f64::INFINITY,
                lower: -1.0,
                upper: 1.0,
            }),
            Some(LogMass {
                value: f64::NEG_INFINITY,
                lower: f64::NEG_INFINITY,
                upper: f64::INFINITY,
            }),
        ];
        for n_chains in [2_usize, 4, 8] {
            assert!(
                assign_chains(&nonfinite, n_chains, 0.5).is_empty(),
                "all-nonfinite masses must return empty assignment for n_chains={n_chains}"
            );
        }

        let big = 1e16_f64;
        let big_cal = Some(LogMass {
            value: big,
            lower: big - 1.0,
            upper: big + 1.0,
        });
        let big_wide = Some(LogMass {
            value: big,
            lower: big - 10.0,
            upper: f64::INFINITY,
        });
        for n_chains in [2_usize, 4, 8] {
            for u in [0.01, 0.25, 0.5, 0.75, 0.99] {
                for pair in [
                    [big_cal, big_cal],
                    [big_wide, big_wide],
                    [big_cal, big_wide],
                ] {
                    let assigned = assign_chains(&pair, n_chains, u);
                    assert_eq!(assigned.len(), n_chains);
                    let c0 = assigned.iter().filter(|&&b| b == 0).count();
                    let c1 = assigned.iter().filter(|&&b| b == 1).count();
                    assert_eq!(
                        c0,
                        n_chains / 2,
                        "1e16 equal masses must split 50/50 for n_chains={n_chains}, u={u}: {assigned:?}"
                    );
                    assert_eq!(c1, n_chains / 2);
                }
            }
        }
    }

    /// Regression test for Astra R2 P1: interleaved calibrated/uncalibrated basins of equal log
    /// mass must NEVER starve calibrated basins under systematic resampling for any `u` in
    /// `[0, 1)` (including `n_chains = 3, u = 0.9` across 3 alternating calibrated/uncalibrated
    /// pairs, where slice-order resampling previously sent all 3 chains to uncalibrated basins).
    #[test]
    fn assign_chains_interleaved_calibrated_and_uncalibrated_never_starves_calibrated() {
        let cal = Some(LogMass {
            value: -10.0,
            lower: -11.0,
            upper: -9.0,
        });
        let uncal = Some(LogMass {
            value: -10.0,
            lower: -15.0,
            upper: f64::INFINITY,
        });
        let interleaved = [cal, uncal, cal, uncal, cal, uncal];
        let rev_interleaved = [uncal, cal, uncal, cal, uncal, cal];
        let u_grid = [
            0.0,
            0.01,
            0.1,
            0.25,
            0.5,
            0.75,
            0.89,
            0.9,
            0.95,
            0.99,
            1.0 - 1e-12,
            1.0_f64.next_down(),
        ];
        for n_chains in [1_usize, 2, 3, 4, 5, 8] {
            let min_cal = n_chains.div_ceil(2);
            for &u in &u_grid {
                let a = assign_chains(&interleaved, n_chains, u);
                assert_eq!(a.len(), n_chains);
                let n_cal_a = a.iter().filter(|&&idx| idx % 2 == 0).count();
                assert!(
                    n_cal_a >= min_cal,
                    "interleaved calibrated basins starved at n_chains={n_chains}, u={u}: \
                     got {n_cal_a} < {min_cal} ({a:?})"
                );

                let b = assign_chains(&rev_interleaved, n_chains, u);
                assert_eq!(b.len(), n_chains);
                let n_cal_b = b.iter().filter(|&&idx| idx % 2 == 1).count();
                assert!(
                    n_cal_b >= min_cal,
                    "reverse-interleaved calibrated basins starved at n_chains={n_chains}, u={u}: \
                     got {n_cal_b} < {min_cal} ({b:?})"
                );
            }
        }
        // Astra R3 IEEE-754 edge case: `1.0 + 1.0_f64.next_down()` rounds to `2.0`, so comparing
        // `u < cumulative - assigned.len() as f64` must still assign both calibrated chains for
        // `n_chains = 4` on `[cal(0), wide(ln 2), cal(0)]`.
        let cal0 = Some(LogMass {
            value: 0.0,
            lower: -1.0,
            upper: 1.0,
        });
        let wide_ln2 = Some(LogMass {
            value: 2.0_f64.ln(),
            lower: -5.0,
            upper: f64::INFINITY,
        });
        let edge = assign_chains(&[cal0, wide_ln2, cal0], 4, 1.0_f64.next_down());
        assert_eq!(edge.len(), 4);
        assert_eq!(
            edge.iter().filter(|&&idx| idx != 1).count(),
            2,
            "1.0_f64.next_down() must still assign 2 calibrated chains on [cal(0), wide(ln 2), cal(0)]: {edge:?}"
        );
    }
}
